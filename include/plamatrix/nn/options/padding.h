#pragma once
#include <string>
#include <vector>
#include <utility>
#include "plamatrix/core/types.h"
#include "plamatrix/core/export.h"
namespace plamatrix::v1
{
    enum class PadMode { Constant, Replicate, Reflect, Circular };
    inline constexpr auto kConstant = PadMode::Constant;
    inline constexpr auto kReplicate = PadMode::Replicate;
    inline constexpr auto kReflect = PadMode::Reflect;
    inline constexpr auto kCircular = PadMode::Circular;
    namespace nn::functional
    {
        /// Padding pairs run from the last axis backwards; negative values crop the input.
        class PLAMATRIX_API PadFuncOptions
        {
        public:
            PadFuncOptions(std::vector<Index> pad) : _pad(std::move(pad)) {}
            const auto& pad() const { return _pad; }
            PadFuncOptions& mode(PadMode mode) { _mode = mode; return *this; }
            PadFuncOptions& mode(const std::string& mode);
            PadMode mode() const { return _mode; }
            PadFuncOptions& value(double value) { _value = value; return *this; }
            double value() const { return _value; }
        private:
            std::vector<Index> _pad;
            PadMode _mode = kConstant;
            double _value = 0;
        };
    }
}
