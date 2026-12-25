#ris_glsl 450 compute

#compute

struct Gaussian {
    vec3 position;
    vec3 normal;
    vec3 f_dc;
    float f_rest[45];
    float opacity;
    vec3 scale;
    vec4 rotation;
};

layout(std140, binding = 1) readonly buffer SplatSSBO {
   Gaussian data[ ];
};

void main() {

}
