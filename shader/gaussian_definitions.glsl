#ris_glsl header

struct Gaussian3D {
    vec3 mean;
    mat3 covariance;
};

struct Gaussian2D {
    vec2 mean;
    mat2 covariance;
};
