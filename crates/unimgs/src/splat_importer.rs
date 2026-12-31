use core::f32;
use std::io::Read;
use std::io::SeekFrom;
use std::path::Path;

use ris_error::prelude::*;
use ris_io::FatPtr;
use ris_math::affine;
use ris_math::color::Color;
use ris_math::color::Rgb;
use ris_math::quaternion::Quat;
use ris_math::vector::Vec2;
use ris_math::vector::Vec3;
use ris_math::vector::Vec4;

use crate::splat_renderer::Gaussian3D;
use crate::splat_renderer::Splat;

pub const SH_COEFFICIENT_LEN: usize = 16;

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct PlyVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub sh_coefficients: [[f32; 3]; SH_COEFFICIENT_LEN],
    pub opacity: f32,
    pub scale: [f32; 3],
    pub rotation: [f32; 4],
}

#[derive(Default, Debug, Clone)]
pub struct Ply {
    pub data: Vec<u8>,
}

impl Ply {
    pub fn len(&self) -> usize {
        self.data.len() / std::mem::size_of::<PlyVertex>()
    }

    pub fn get(&self, index: usize) -> RisResult<PlyVertex> {
        let mut c = std::io::Cursor::new(&self.data);
        let f = &mut c;
        let addr = index * std::mem::size_of::<PlyVertex>();
        ris_io::seek(f, SeekFrom::Start(addr as u64))?;

        let position = ris_io::read_vec3(f)?.into();
        let normal = ris_io::read_vec3(f)?.into();
        let mut sh_coefficients = [[0.0; 3]; SH_COEFFICIENT_LEN];
        for x in sh_coefficients.iter_mut() {
            let Vec3(r, g, b) = ris_io::read_vec3(f)?;
            x[0] = r;
            x[1] = g;
            x[2] = b;
        }
        let opacity = ris_io::read_f32(f)?;
        let scale = ris_io::read_vec3(f)?.into();

        // swizzle components as my quaternions are defined different to 3DGS
        let Vec4(r, x, y, z) = ris_io::read_vec4(f)?;
        let rotation = Quat(x, y, z, r).into();

        let v = PlyVertex {
            position,
            normal,
            sh_coefficients,
            opacity,
            scale,
            rotation,
        };

        Ok(v)
    }

    pub fn set(&mut self, index: usize, v: PlyVertex) -> RisResult<()> {
        let mut c = std::io::Cursor::new(&mut self.data);
        let f = &mut c;
        let addr = index * std::mem::size_of::<Ply>();
        ris_io::seek(f, SeekFrom::Start(addr as u64))?;

        ris_io::write_vec3(f, v.position.into())?;
        ris_io::write_vec3(f, v.normal.into())?;
        for &x in v.sh_coefficients.iter() {
            ris_io::write_vec3(f, x.into())?;
        }
        ris_io::write_f32(f, v.opacity)?;
        ris_io::write_vec3(f, v.scale.into())?;

        // swizzle components as my quaternions are defined different to 3DGS
        let Quat(x, y, z, r) = v.rotation.into();
        ris_io::write_vec4(f, Vec4(r, x, y, z))?;

        Ok(())
    }
}

pub fn import(path: impl AsRef<Path>) -> RisResult<Splat> {
    // read header
    let mut file = std::fs::File::open(&path)?;
    let f = &mut file;

    let mut header = vec![];
    loop {
        let line = read_line(f)?;
        header.push(line.clone());

        if line == "end_header" {
            break;
        }
    }

    // assert correct format
    ris_error::assert!(header.len() == 66)?;
    ris_error::assert!(header[0] == "ply")?;
    ris_error::assert!(header[1] == "format binary_little_endian 1.0")?;
    ris_error::assert!(header[2].starts_with("element vertex"))?;

    let expected = [
        "property float x",
        "property float y",
        "property float z",
        "property float nx",
        "property float ny",
        "property float nz",
        "property float f_dc_0",
        "property float f_dc_1",
        "property float f_dc_2",
        "property float f_rest_0",
        "property float f_rest_1",
        "property float f_rest_2",
        "property float f_rest_3",
        "property float f_rest_4",
        "property float f_rest_5",
        "property float f_rest_6",
        "property float f_rest_7",
        "property float f_rest_8",
        "property float f_rest_9",
        "property float f_rest_10",
        "property float f_rest_11",
        "property float f_rest_12",
        "property float f_rest_13",
        "property float f_rest_14",
        "property float f_rest_15",
        "property float f_rest_16",
        "property float f_rest_17",
        "property float f_rest_18",
        "property float f_rest_19",
        "property float f_rest_20",
        "property float f_rest_21",
        "property float f_rest_22",
        "property float f_rest_23",
        "property float f_rest_24",
        "property float f_rest_25",
        "property float f_rest_26",
        "property float f_rest_27",
        "property float f_rest_28",
        "property float f_rest_29",
        "property float f_rest_30",
        "property float f_rest_31",
        "property float f_rest_32",
        "property float f_rest_33",
        "property float f_rest_34",
        "property float f_rest_35",
        "property float f_rest_36",
        "property float f_rest_37",
        "property float f_rest_38",
        "property float f_rest_39",
        "property float f_rest_40",
        "property float f_rest_41",
        "property float f_rest_42",
        "property float f_rest_43",
        "property float f_rest_44",
        "property float opacity",
        "property float scale_0",
        "property float scale_1",
        "property float scale_2",
        "property float rot_0",
        "property float rot_1",
        "property float rot_2",
        "property float rot_3",
        "end_header",
    ];

    ris_error::assert!(header[3..] == expected)?;

    // read payload
    let vertex_count: usize = header[2]
        .split(' ')
        .last()
        .ris_expect("entry to exist")?
        .parse()?;

    let payload_addr = ris_io::seek(f, SeekFrom::Current(0))?;
    let end_addr = ris_io::seek(f, SeekFrom::End(0))?;

    let expected_size = vertex_count * std::mem::size_of::<PlyVertex>();
    let actual_size = (end_addr - payload_addr) as usize;
    ris_error::assert!(
        expected_size == actual_size,
        "expected {} to be equal to {}",
        expected_size,
        actual_size,
    )?;

    let fat_ptr = FatPtr::begin_end(payload_addr, end_addr)?;
    let data = ris_io::read_at(f, fat_ptr)?;
    let ply = Ply { data };

    // convert to GPU format
    let mut splat = Vec::with_capacity(ply.len());
    let mut time_since_last_log = std::time::Instant::now();
    for i in 0..ply.len() {
        let now = std::time::Instant::now();
        let diff = now - time_since_last_log;
        if diff > std::time::Duration::from_secs(1) {
            let progress = 97.3 * (i + 1) as f32 / ply.len() as f32;
            ris_log::trace!(
                "convert for gpu usage... {:0.1}% ({}/{})",
                progress,
                i,
                ply.len()
            );
            time_since_last_log = now;
        }

        //let v = ply.get(i)?;
        //let r = affine::rotation(v.rotation.into());
        //let s = affine::scale(v.scale.into());
        //let sigma = r * s * s.transpose() * r.transpose();

        //let v = Gaussian3D {
        //    mean: v.position.into(),
        //    covariance: sigma,
        //};
        //splat.push(v);

        // TODO debug
        let r = affine::rotation(Quat::IDENTITY);
        let s = affine::scale(Vec3::new(0.1));
        let sigma = r * s * s.transpose() * r.transpose();
        let v = Gaussian3D {
            mean: Vec3(1.0, 0.0, 0.0),
            covariance: sigma,
            sh: [
                Rgb(0.0, 0.0, 0.0),
                Rgb(0.0, -2.0, 0.0),
                Rgb(0.0, 0.0, 2.0),
                Rgb(-2.0, 0.0, 0.0),

                Rgb(2.0, 0.0, 0.0),
                Rgb(0.0, 2.0, 0.0),
                Rgb(0.0, 0.0, 2.0),
                Rgb(2.0, 0.0, 0.0),
                Rgb(0.0, 2.0, 0.0),

                Rgb(2.0, 0.0, 0.0),
                Rgb(0.0, 2.0, 0.0),
                Rgb(0.0, 0.0, 2.0),
                Rgb(2.0, 0.0, 0.0),
                Rgb(0.0, 2.0, 0.0),
                Rgb(0.0, 0.0, 2.0),
                Rgb(2.0, 0.0, 0.0),
            ],
            opacity: 1.0,
        };
        splat.push(v);

        //let r = affine::rotation(Quat::IDENTITY);
        //let s = affine::scale(Vec3(0.1, 0.2, 0.3));
        //let sigma = r * s * s.transpose() * r.transpose();
        //let v = Gaussian3D {
        //    mean: Vec3(0.0, 1.0, 0.0),
        //    covariance: sigma,
        //    opacity: 1.0,
        //};
        //splat.push(v);

        //let r = affine::rotation(Quat::from_angle_axis(f32::consts::FRAC_PI_2, Vec3::RIGHT));
        //let s = affine::scale(Vec3(0.1, 0.2, 0.3));
        //let sigma = r * s * s.transpose() * r.transpose();
        //let v = Gaussian3D {
        //    mean: Vec3(0.0, 0.0, 1.0),
        //    covariance: sigma,
        //    opacity: 0.5,
        //};
        //splat.push(v);

        break;
    }

    Ok(splat)
}

fn read_line(stream: &mut impl Read) -> RisResult<String> {
    let newline = 0x0A;
    let mut bytes = vec![];
    loop {
        let b = ris_io::read_u8(stream)?;
        if b == newline {
            break;
        }

        bytes.push(b);
    }

    let line = String::from_utf8(bytes)?;
    Ok(line)
}
