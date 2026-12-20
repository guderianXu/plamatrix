#pragma once

#include <optional>

#include "plamatrix/core/device.h"

namespace plamatrix::v1
{
    /// Optional tensor properties. Factories default to kDefaultFloat and GPU-first Auto;
    /// conversions inherit unspecified properties from the source tensor.
    class TensorOptions
    {
    public:
        TensorOptions() noexcept = default;
        TensorOptions(ScalarType value) noexcept : _dtype(value) {}
        TensorOptions(Device value) noexcept : _device(value) {}
        TensorOptions(DeviceType type, int index = 0) noexcept : _device(Device(type, index)) {}

        /// Return modified options without mutating this object; nullopt clears a field.
        [[nodiscard]] TensorOptions dtype(std::optional<ScalarType> value) const noexcept
        {
            auto result = *this;
            result._dtype = value;
            return result;
        }
        [[nodiscard]] TensorOptions device(std::optional<Device> value) const noexcept
        {
            auto result = *this;
            result._device = value;
            return result;
        }
        [[nodiscard]] TensorOptions device(DeviceType type, int index = 0) const noexcept
        {
            return device(Device(type, index));
        }
        ScalarType dtype() const noexcept { return _dtype.value_or(kDefaultFloat); }
        Device device() const noexcept { return _device.value_or(Device()); }
        bool has_dtype() const noexcept { return _dtype.has_value(); }
        bool has_device() const noexcept { return _device.has_value(); }
        std::optional<ScalarType> dtype_opt() const noexcept { return _dtype; }
        std::optional<Device> device_opt() const noexcept { return _device; }

        /// Merge explicitly specified fields from overrides into a copy of these options.
        [[nodiscard]] TensorOptions merge_in(TensorOptions overrides) const noexcept
        {
            auto result = *this;
            if (overrides.has_dtype()) result._dtype = overrides._dtype;
            if (overrides.has_device()) result._device = overrides._device;
            return result;
        }
    private:
        std::optional<ScalarType> _dtype;
        std::optional<Device> _device;
    };
}
