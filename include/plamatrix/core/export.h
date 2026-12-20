#pragma once

#if defined(_WIN32) && defined(PLAMATRIX_BUILD_SHARED)
#if defined(PLAMATRIX_BUILDING_LIBRARY)
#define PLAMATRIX_API __declspec(dllexport)
#else
#define PLAMATRIX_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define PLAMATRIX_API __attribute__((visibility("default")))
#else
#define PLAMATRIX_API
#endif
