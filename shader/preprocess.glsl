#ris_glsl 450 compute

#include gaussian_definitions.glsl

#compute

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 view;
    vec2 focal;
    vec2 tan_fov;
    uint gaussian_count;
    uint screen_width;
    uint screen_height;
} ubo;

layout(std430, binding = 1) readonly buffer SplatSSBO {
    Gaussian3D gaussians[];
} splat;

layout(std430, binding = 2) writeonly buffer ProjectedSSBO {
    Gaussian2D gaussians[];
} projected;

layout (local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= ubo.gaussian_count)
        return;

    Gaussian3D g = splat.gaussians[i];

    // project covariance
    vec3 t = (ubo.view * vec4(g.mean, 1.0)).xyz;

    const float limx = 1.3f * ubo.tan_fov.x;
    const float limy = 1.3f * ubo.tan_fov.y;
    const float txtz = t.x / t.z;
    const float tytz = t.y / t.z;
    t.x = min(limx, max(-limx, txtz)) * t.z;
    t.y = min(limy, max(-limy, tytz)) * t.z;
    
    mat3 W = mat3(ubo.view);
    mat3x2 J = mat3x2(
        ubo.focal.x / t.z, 0.0f,
        0.0f, ubo.focal.y / t.z,
        -ubo.focal.x * t.x / (t.z * t.z), 
        -ubo.focal.y * t.y / (t.z * t.z)
    );

    mat2 cov2D = J * W * g.covariance * transpose(W) * transpose(J);

    // project mean
    vec2 mean2D = vec2(
        ubo.focal.x * t.x / t.z,
        ubo.focal.y * t.y / t.z
    );

    mean2D += vec2(
        ubo.screen_width * 0.5,
        ubo.screen_height * 0.5
    );

    // write to storage
    projected.gaussians[i].mean = mean2D;
    projected.gaussians[i].covariance = cov2D;
}
