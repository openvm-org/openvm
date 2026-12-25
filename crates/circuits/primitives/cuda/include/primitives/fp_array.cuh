#pragma once

#include "trace_access.h"

template <size_t N> struct FpArray {
    uint32_t v[N];

    __device__ RowSlice as_row() { return RowSlice((Fp *)&v[0], 1); }

    __device__ static FpArray from_row(RowSlice slice, size_t length = N) {
        FpArray result;
        for (int i = 0; i < length; i++) {
            result.v[i] = slice[i].asRaw();
        }
        for (int i = length; i < N; i++) {
            result.v[i] = 0;
        }
        return result;
    }

    __device__ static FpArray from_raw_array(uint32_t const raw[N]) {
        FpArray result;
        for (int i = 0; i < N; i++) {
            result.v[i] = raw[i];
        }
        return result;
    }

    __device__ static FpArray from_u32_array(uint32_t const arr[N]) {
        FpArray result;
        for (int i = 0; i < N; i++) {
            result.v[i] = Fp(arr[i]).asRaw();
        }
        return result;
    }

    __device__ static FpArray from_u8_array(uint8_t const arr[N]) {
        FpArray result;
        for (int i = 0; i < N; i++) {
            result.v[i] = Fp(arr[i]).asRaw();
        }
        return result;
    }
};

__host__ __device__ inline uint32_t fp_raw_to_canonical_u32(uint32_t raw) {
#ifdef __CUDA_ARCH__
    return Fp::fromRaw(raw).asUInt32();
#else
    uint64_t x = static_cast<uint64_t>(raw);
    uint64_t t = (x * static_cast<uint64_t>(Fp::M)) & static_cast<uint64_t>(Fp::MONTY_MASK);
    uint64_t u = t * static_cast<uint64_t>(Fp::P);
    uint64_t x_sub_u = x - u;
    bool underflow = x < u;
    uint32_t x_sub_u_hi = static_cast<uint32_t>(x_sub_u >> Fp::MONTY_BITS);
    return x_sub_u_hi + (underflow ? Fp::P : 0u);
#endif
}

template <size_t N> __host__ __device__ bool operator<(const FpArray<N> &a, const FpArray<N> &b) {
    for (size_t i = 0; i < N; i++) {
        if (a.v[i] != b.v[i]) {
            return fp_raw_to_canonical_u32(a.v[i]) < fp_raw_to_canonical_u32(b.v[i]);
        }
    }
    return false;
}

template <size_t N> __host__ __device__ bool operator==(const FpArray<N> &a, const FpArray<N> &b) {
    for (size_t i = 0; i < N; i++) {
        if (a.v[i] != b.v[i]) {
            return false;
        }
    }
    return true;
}

struct Fp16CompareOp {
    __host__ __device__ bool operator()(const FpArray<16> &a, const FpArray<16> &b) const {
        return a < b;
    }
};
