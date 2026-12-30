#ris_glsl 450 vertex fragment

#include gaussian_definitions.glsl

#vertex

layout(location = 0) in vec2 in_vertex;

#io vertex fragment
layout(location = 0) IN_OUT vec4 IN_OUT_vertex;

#fragment

layout(set = 0, binding = 0) uniform UniformBufferObject {
    uint screen_width;
    uint screen_height;
} ubo;

layout(std430, binding = 1) readonly buffer ProjectedSSBO {
    Gaussian2D gaussians[];
} projected;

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
        (uv.x + 1.0) * 0.5 * ubo.screen_width,
        (uv.y + 1.0) * 0.5 * ubo.screen_height
    );

    Gaussian2D g = projected.gaussians[0];

    vec2 d = pixel - g.mean;
    float power = -0.5 * dot(
        d,
        inverse(g.covariance) * d
    );

    if (power < -4.5) {
        discard;
    }

    float G = exp(power);
    float alpha = 1.0 * G; // use g.opacity here

    out_color = vec4(alpha, 0.0, 0.0, alpha);
}
