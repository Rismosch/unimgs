#ris_glsl 450 vertex fragment

#include util/util.glsl
#include splat_definitions.glsl

#vertex

layout(location = 0) in vec2 in_vertex;

#io vertex fragment
layout(location = 0) IN_OUT vec4 IN_OUT_vertex;

#fragment

layout(set = 0, binding = 0) uniform UniformBufferObject {
    uint screen_width;
    uint screen_height;
} ubo;

layout(std430, binding = 1) readonly buffer SplatSSBO {
    Gaussian3D gaussians[];
} splat3D;

layout(std430, binding = 2) readonly buffer PreprocessedSSBO {
    Gaussian2D gaussians[];
} splat2D;

layout(location = 0) out vec4 out_color;

#vertex
void main() {
    out_vertex = vec4(in_vertex, 0.0, 1.0);
    gl_Position = out_vertex;
}

#fragment
void main() {
    vec2 uv = vec2(in_vertex);
    vec2 pixel = vec2(
        //(uv.x + 1.0) * 0.5 * ubo.screen_width,
        //(uv.y + 1.0) * 0.5 * ubo.screen_height
        ndc_to_pix(uv.x, ubo.screen_width),
        ndc_to_pix(uv.y, ubo.screen_height)
    );

    int idx = 0;

    Gaussian3D g3d = splat3D.gaussians[idx];
    Gaussian2D g2d = splat2D.gaussians[idx];

    vec2 d = pixel - g2d.mean;
    float power = -0.5 * dot(
        d,
        g2d.conic * d
    );

    if (power < -4.5) {
        discard;
    }

    float G = exp(power);
    float alpha = g3d.opacity * G;

    out_color = vec4(g2d.color, alpha);
}
