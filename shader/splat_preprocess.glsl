#ris_glsl 450 compute

#include util/util.glsl
#include splat_definitions.glsl

#compute

// bound buffers
layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
    vec2 focal;
    vec2 tan_fov;
    uint gaussian_count;
    uint screen_width;
    uint screen_height;
    vec3 camera_pos;
} ubo;

layout(std430, binding = 1) readonly buffer SplatSSBO {
    Gaussian3D gaussians[];
} splat3D;

layout(std430, binding = 2) writeonly buffer PreprocessedSSBO {
    Gaussian2D gaussians[];
} splat2D;

// constants
const uint SH_DEG = 3;
const float SH_C0 = 0.28209479177387814f;
const float SH_C1 = 0.4886025119029199f;
const float SH_C2[] = {
	1.0925484305920792f,
	-1.0925484305920792f,
	0.31539156525252005f,
	-1.0925484305920792f,
	0.5462742152960396f
};
const float SH_C3[] = {
	-0.5900435899266435f,
	2.890611442640554f,
	-0.4570457994644658f,
	0.3731763325901154f,
	-0.4570457994644658f,
	1.445305721320277f,
	-0.5900435899266435f
};

const bool ANTIALIASING = false;

// execution layout
layout (local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

void main() {
    const uint i = gl_GlobalInvocationID.x;
    if (i >= ubo.gaussian_count) {
        return;
    }

    const Gaussian3D g = splat3D.gaussians[i];

    // near culling
    vec3 t = (ubo.view * vec4(g.mean, 1.0)).xyz;
    if (t.z < 0.2f) {
        return;
    }

    // project mean
    vec2 mean2D = vec2(
        ubo.focal.x * t.x / t.z,
        ubo.focal.y * t.y / t.z
    );

    mean2D += vec2(
        ubo.screen_width * 0.5,
        ubo.screen_height * 0.5
    );

    // compute 2d screen-space covariance matrix
    const float limx = 1.3f * ubo.tan_fov.x;
    const float limy = 1.3f * ubo.tan_fov.y;
    const float txtz = t.x / t.z;
    const float tytz = t.y / t.z;
    t.x = min(limx, max(-limx, txtz)) * t.z;
    t.y = min(limy, max(-limy, tytz)) * t.z;
    
    const mat3 W = mat3(ubo.view);
    const mat3x2 J = mat3x2(
        ubo.focal.x / t.z, 0.0f,
        0.0f, ubo.focal.y / t.z,
        -ubo.focal.x * t.x / (t.z * t.z), 
        -ubo.focal.y * t.y / (t.z * t.z)
    );

    mat2 cov2D = J * W * g.covariance * transpose(W) * transpose(J);

    const float h_var = 0.3f;
    const float det_cov = determinant(cov2D);
    cov2D[0][0] += h_var;
    cov2D[1][1] += h_var;
    const float det_cov_plus_h_cov = determinant(cov2D);
    float h_convolution_scaling = 1.0f;

    if (ANTIALIASING) {
        h_convolution_scaling = sqrt(max(0.000025f, det_cov / det_cov_plus_h_cov));
    }

    // invert covariance
    const float det = det_cov_plus_h_cov;
    if (det_cov_plus_h_cov < 1e-6) {
        return;
    }

    mat2 conic = inverse(cov2D);

    // compute extent in screenspace
    const vec3 p_orig = g.mean;
    const vec4 p_hom = ubo.proj * ubo.view * vec4(p_orig, 1.0);
    const vec3 p_proj = p_hom.xyz / (p_hom.w + 0.0000001f);

    const float mid = 0.5f * (cov2D[0][0] - cov2D[1][1]);
    const float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
    const float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
    const float my_radius = ceil(3.0f * sqrt(max(lambda1, lambda2)));
    const vec2 point_image = vec2(
        ndc_to_pix(p_proj.x, ubo.screen_width),
        ndc_to_pix(p_proj.y, ubo.screen_height)
    );

    // spherical harmonics
    const vec3 pos = g.mean;
    const vec3 dir = normalize(pos - ubo.camera_pos);

    vec3 color = SH_C0 * g.sh[0];
    if (SH_DEG > 0) {
        const float x = dir.x;
        const float y = dir.y;
        const float z = dir.z;

        color -= SH_C1 * y * g.sh[1];
        color += SH_C1 * z * g.sh[2];
        color -= SH_C1 * x * g.sh[3];

        if (SH_DEG > 1) {
            const float xx = x * x;
            const float yy = y * y;
            const float zz = z * z;
            const float xy = x * y;
            const float yz = y * z;
            const float xz = x * z;

            color += SH_C2[0] * xy * g.sh[4];
            color += SH_C2[1] * yz * g.sh[5];
            color += SH_C2[2] * (2.0f * zz - xx - yy) * g.sh[6];
            color += SH_C2[3] * xz * g.sh[7];
            color += SH_C2[4] * (xx - yy) * g.sh[8];

            if (SH_DEG > 2) {
                color += SH_C3[0] * y * (3.0f * xx - yy) * g.sh[9];
                color += SH_C3[1] * xy * z * g.sh[10];
                color += SH_C3[2] * y * (4.0f * zz - xx - yy) * g.sh[11];
                color += SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * g.sh[12];
                color += SH_C3[4] * x * (4.0f * zz - xx - yy) * g.sh[13];
                color += SH_C3[5] * z * (xx - yy) * g.sh[14];
                color += SH_C3[6] * x * (xx - 3.0f * yy) * g.sh[15];
            }
        }
    }

    color += 0.5f;
    color = max(color, 0.0f);

    // write to storage
    splat2D.gaussians[i].mean = mean2D;
    splat2D.gaussians[i].conic = conic;
    splat2D.gaussians[i].color = color;
}
