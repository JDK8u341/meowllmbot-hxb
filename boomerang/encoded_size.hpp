// Byte count of the base85 policy for the loaded training harness.
#pragma once
#ifdef JD_SIX
constexpr size_t weight_bits=6;
#else
constexpr size_t weight_bits=8;
#endif
constexpr size_t policy_bytes=(320*192+192*192+192*144+144*48)*weight_bits/8
                              +(192+192+144+48)*8;
#ifdef JD_EQUALIZE
constexpr size_t alt_length=(policy_bytes+320*4)/4*5;
#else
constexpr size_t alt_length=policy_bytes/4*5;
#endif
