use std::f32::consts::PI;

use crate::affine;
use crate::matrix::Mat4;
use crate::quaternion::Quat;
use crate::vector::Vec3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScreenspaceZ {
    /// 0=near and 1=far
    /// for z-buffer, use less-operator and clear with 1.0
    Forward,
    /// use for projection matrix, where 0=far and 1=near,
    /// for z_buffer, use greater-operator and clear with 0.0
    Backward,
}

#[derive(Debug, Clone)]
pub struct Camera {
    pub position: Vec3,
    pub orientation: Quat,

    pub fovy: f32,
    pub aspect_ratio: f32, // width / height
    pub near: f32,
    pub far: f32,

    screenspace_z: ScreenspaceZ,
}

impl Camera {
    #[inline]
    pub fn new(screenspace_z: ScreenspaceZ) -> Self {
        Self {
            position: Default::default(),
            orientation: Default::default(),

            fovy: 60f32.to_radians(),
            aspect_ratio: 16. / 9.,
            near: 0.1,
            far: 10000.0,

            screenspace_z,
        }
    }
    #[inline]
    pub fn screenspace_z(&self) -> ScreenspaceZ {
        self.screenspace_z
    }

    #[inline]
    pub fn view(&self) -> Mat4 {
        // my coordinate system is
        //  x => right
        //  y => forward
        //  z => upward
        //
        // vulkans coordinate system is
        //  x => right
        //  y => down
        //  z => forward
        //
        //  a single rotation is sufficiant to translate one to the other

        let default_rotation = Quat::from((0.5 * PI, Vec3::RIGHT));
        let camera_rotation = self.orientation.conjugate();
        let rotation = default_rotation * camera_rotation;
        let translation = -self.position;

        let translation_mat = affine::translation(translation);
        let rotation_mat = Mat4::from(affine::rotation(rotation));

        rotation_mat * translation_mat
    }

    #[inline]
    pub fn proj(&self) -> Mat4 {
        let n = self.near;
        let f = self.far;
        let e = 1.0 / f32::tan(self.fovy * 0.5);

        let mut mat = Mat4::new(0.0);

        match self.screenspace_z {
            ScreenspaceZ::Forward => {
                mat.0.0 = e / self.aspect_ratio;
                mat.1.1 = e;
                mat.2 .2 = f / (f - n);
                mat.2.3 = 1.0;
                mat.3 .2 = -(f * n) / (f - n);
            },
            ScreenspaceZ::Backward => {
                mat.0.0 = e / self.aspect_ratio;
                mat.1.1 = e;
                mat.2.2 = -n / (f - n);
                mat.2.3 = 1.0;
                mat.3.2 = f * n / (f - n);

            },
        }

        mat
    }
}
