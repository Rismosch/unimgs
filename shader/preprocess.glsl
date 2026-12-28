#ris_glsl 450 compute

#compute

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 view;
    vec2 focal;
    vec2 tan_fov;
    uint gaussian_count;
} ubo;

struct Gaussian {
    vec3 mean;
    mat3 covariance;
};

layout(std140, binding = 1) readonly buffer SplatSSBO {
    Gaussian gaussians[];
} splat;

layout(std140, binding = 2) writeonly buffer ProjectedSSBO {
    mat2 covariance[];
} projected;

layout (local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

// Forward version of 2D covariance matrix computation
mat2 computeCov2D(vec3 mean, vec2 focal, vec2 tan_fov, mat3 cov3D, mat4 view)
{
    vec3 t = (view * vec4(mean, 1.0)).xyz;

    const float limx = 1.3f * tan_fov.x;
    const float limy = 1.3f * tan_fov.y;
    const float txtz = t.x / t.z;
    const float tytz = t.y / t.z;
    t.x = min(limx, max(-limx, txtz)) * t.z;
    t.y = min(limy, max(-limy, tytz)) * t.z;
    
    mat3 W = mat3(view);
    mat3x2 J = mat3x2(
        focal.x / t.z, 0.0f,
        0.0f, focal.y / t.z,
        -focal.x * t.x / (t.z * t.z), 
        -focal.y * t.y / (t.z * t.z)
    );

    mat2 cov = J * W * cov3D * transpose(W) * transpose(J);
    return cov;
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= ubo.gaussian_count)
        return;

    Gaussian g = splat.gaussians[i];

    mat2 cov2D = computeCov2D(
        g.mean,
        ubo.focal,
        ubo.tan_fov,
        g.covariance,
        mat3(ubo.view)
    );

    projected.covariance[i] = cov2D;
}
