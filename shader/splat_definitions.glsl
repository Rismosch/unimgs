#ris_glsl header

struct Gaussian3D {
    vec3 mean;
    mat3 covariance;
    vec3 sh[16];
    float opacity;
};

struct Gaussian2D {
    vec2 mean;
    mat2 covariance;
    vec3 color;
};

