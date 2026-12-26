#ris_glsl 450 compute

#compute

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat3 W; // linear view matrix
    mat3x2 J; // jacobian
    uint gaussian_count;
} ubo;

layout(std140, binding = 1) readonly buffer CovarianceSSBO {
   mat3 covariance[];
} splat;

layout(std140, binding = 2) writeonly buffer ProjectedSSBO {
   mat2 covariance[];
} projected;

layout (local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= ubo.gaussian_count)
        return;

    mat3 W = ubo.W;
    mat3x2 J = ubo.J;
    mat3 sigma = splat.covariance[i];

    mat2 sigma_ = J * W * sigma * transpose(W) * transpose(J);
    projected.covariance[i] = mat2(sigma_);
}
