#pragma once

#include "plamatrix/core/export.h"
#include "plamatrix/core/scalar_type.h"

namespace plamatrix::v1
{
    /// Runtime device identity; Auto resolves by capability in GPU-first order.
    enum class DeviceType
    {
        Auto,
        CPU,
        CUDA,
        OpenCL,
        Vulkan
    };

    inline constexpr auto kAuto = DeviceType::Auto;
    inline constexpr auto kCPU = DeviceType::CPU;
    inline constexpr auto kCUDA = DeviceType::CUDA;
    inline constexpr auto kOpenCL = DeviceType::OpenCL;
    inline constexpr auto kVulkan = DeviceType::Vulkan;

    /// A concrete device index, or Auto (CUDA -> OpenCL -> Vulkan -> CPU).
    /// This runtime descriptor is distinct from internal::Device's storage template tag.
    class Device
    {
    public:
        constexpr Device(DeviceType type = kAuto, int index = 0) noexcept : _type(type), _index(index) {}
        constexpr DeviceType type() const noexcept { return _type; }
        constexpr int index() const noexcept { return _index; }
        constexpr bool is_cpu() const noexcept { return _type == kCPU; }
        constexpr bool is_cuda() const noexcept { return _type == kCUDA; }
        friend constexpr bool operator==(Device left, Device right) noexcept
        {
            return left._type == right._type && left._index == right._index;
        }
        friend constexpr bool operator!=(Device left, Device right) noexcept { return !(left == right); }
    private:
        DeviceType _type;
        int _index;
    };

    /// Resolve Auto using enabled backends and dtype support. Explicit requests never fall back.
    PLAMATRIX_API Device defaultDevice(ScalarType dtype = kDefaultFloat);
    /// Probe an enabled backend/device and its dtype capability without allocating a tensor.
    PLAMATRIX_API bool isAvailable(Device device, ScalarType dtype = kDefaultFloat);
}
