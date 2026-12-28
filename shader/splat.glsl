#ris_glsl 450 vertex fragment

#vertex

layout(location = 0) in vec2 in_vertex;

#io vertex fragment
layout(location = 0) IN_OUT vec4 IN_OUT_vertex;

#fragment
layout(location = 0) out vec4 out_color;

#vertex
void main() {
    out_vertex = vec4(in_vertex, 0.0, 1.0);

    gl_Position = out_vertex;
}

#fragment
void main() {
    vec2 uv = vec2(in_vertex);
    out_color = vec4(uv, 0.0, 1.0);
}
