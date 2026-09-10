# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
# Shared genotype decoding, likelihood, and reproducible CV helpers

from libc.stdint cimport uint8_t, uint64_t

ctypedef uint8_t u8
ctypedef float f32


cdef extern from *:
    """
    #include <stdint.h>

    static inline uint64_t fm_fold_reduce(
            uint64_t value, uint64_t folds) {
    #if defined(__SIZEOF_INT128__)
        return (uint64_t)(((__uint128_t)value * folds) >> 64);
    #else
        return value % folds;
    #endif
    }

    """
    uint64_t fm_fold_reduce(uint64_t, uint64_t) noexcept nogil


### Decode one PLINK two-bit genotype code
cdef inline u8 decodeCode(const u8 code) noexcept nogil:
    if code == 0:
        return 2
    if code == 1:
        return 9
    return 3 - code


### Decode one genotype from a packed row
cdef inline u8 decodePacked(
        const u8* row, const Py_ssize_t i
    ) noexcept nogil:
    return decodeCode((row[i >> 2] >> ((i & 3) << 1)) & 3)


### Identify one exactly uniform genotype-likelihood triplet
cdef inline bint flatLikelihood(const f32 l0, const f32 l1, const f32 l2) noexcept nogil:
    return l0 == l1 and l1 == l2


### Hash one genotype entry for CV assignment
cdef inline uint64_t foldHash(
        const uint64_t i, const uint64_t seed
    ) noexcept nogil:
    cdef uint64_t x = i + seed + <uint64_t>0x9E3779B97F4A7C15
    x = (x ^ (x >> 30)) * <uint64_t>0xBF58476D1CE4E5B9
    x = (x ^ (x >> 27)) * <uint64_t>0x94D049BB133111EB
    return x ^ (x >> 31)


### Assign one genotype entry to a CV fold
cdef inline Py_ssize_t entryFold(
        const uint64_t i, const uint64_t seed, const Py_ssize_t folds
    ) noexcept nogil:
    return <Py_ssize_t>fm_fold_reduce(foldHash(i, seed), <uint64_t>folds)


### Test whether one genotype entry is held out
cdef inline bint heldOut(
        const Py_ssize_t j, const Py_ssize_t i, const Py_ssize_t N,
        const Py_ssize_t fold, const Py_ssize_t folds, const uint64_t seed
    ) noexcept nogil:
    return entryFold(j * N + i, seed, folds) == fold
