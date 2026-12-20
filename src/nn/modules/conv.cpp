#include "plamatrix/nn/modules/conv.h"
#include "../conv_options.h"

#include <cmath>
#include <random>

namespace plamatrix::v1::nn
{
    namespace
    {
        void initialize(Tensor& tensor, double bound)
        {
            auto host = empty(tensor.sizes(), tensor.options().device(kCPU));
            thread_local std::mt19937_64 generator(std::random_device{}());
            std::uniform_real_distribution<double> distribution(-bound, bound);
            for (Index index = 0; index < host.numel(); ++index)
            {
                if (host.dtype() == kFloat32) host.data_ptr<float>()[index] = static_cast<float>(distribution(generator));
                else host.data_ptr<double>()[index] = distribution(generator);
            }
            tensor.copy_(host);
        }
    }

    Conv2d::Conv2d(Conv2dOptions options)
        : _options(std::move(options)), _workspace(std::make_unique<internal::convolution::ConvWorkspace>())
    {
        if (_options.tensorOptions().dtype() != kFloat32 && _options.tensorOptions().dtype() != kFloat64)
            throw std::invalid_argument("Conv2d requires floating dtype");
        if (_options.groups() <= 0 || _options.in_channels() <= 0 || _options.out_channels() <= 0 ||
            _options.in_channels() % _options.groups() != 0 || _options.out_channels() % _options.groups() != 0 ||
            _options.kernel_size()[0] <= 0 || _options.kernel_size()[1] <= 0)
            throw std::invalid_argument("Invalid Conv2d module channels/groups/kernel size");
        for (int axis = 0; axis < 2; ++axis)
        {
            if (_options.stride()[axis] <= 0 || _options.dilation()[axis] <= 0 || _options.padding()[axis] < 0)
                throw std::invalid_argument("Invalid Conv2d module stride/dilation/padding");
        }
        weight = empty({_options.out_channels(), _options.in_channels() / _options.groups(),
                        _options.kernel_size()[0], _options.kernel_size()[1]}, _options.tensorOptions());
        const auto fan_in = weight.numel() / _options.out_channels();
        const auto bound = 1.0 / std::sqrt(static_cast<double>(fan_in));
        initialize(weight, bound);
        if (_options.bias())
        {
            bias = empty({_options.out_channels()}, weight.options());
            initialize(bias, bound);
        }
    }

    Conv2d::~Conv2d() = default;
    Conv2d::Conv2d(Conv2d&&) noexcept = default;
    Conv2d& Conv2d::operator=(Conv2d&&) noexcept = default;

    Tensor Conv2d::forward(const Tensor& input)
    {
        Tensor output;
        apply(input, output);
        return output;
    }

    void Conv2d::apply(const Tensor& input, Tensor& output)
    {
        if (!_workspace) throw std::logic_error("Conv2d module was moved from");
        if (!weight.defined() || weight.sizes() != std::vector<Index>{_options.out_channels(),
            _options.in_channels() / _options.groups(), _options.kernel_size()[0], _options.kernel_size()[1]})
            throw std::invalid_argument("Conv2d module weight shape differs from options");
        if (_options.bias() != bias.defined()) throw std::invalid_argument("Conv2d module bias differs from options");
        internal::convolution::runConv2d(input, weight, output, detail::convolutionOptions(_options, bias), *_workspace);
    }

    Conv2d& Conv2d::to(Device device)
    {
        if (!_workspace) throw std::logic_error("Conv2d module was moved from");
        auto new_weight = weight.to(device);
        auto new_bias = bias.defined() ? bias.to(new_weight.device()) : Tensor();
        weight = std::move(new_weight);
        bias = std::move(new_bias);
        _options.device(weight.device());
        _workspace->reset();
        return *this;
    }

    Conv2d& Conv2d::to(ScalarType dtype)
    {
        if (dtype != kFloat32 && dtype != kFloat64) throw std::invalid_argument("Conv2d requires floating dtype");
        if (!_workspace) throw std::logic_error("Conv2d module was moved from");
        auto new_weight = weight.to(dtype);
        auto new_bias = bias.defined() ? bias.to(dtype) : Tensor();
        weight = std::move(new_weight);
        bias = std::move(new_bias);
        _options.dtype(dtype);
        _workspace->reset();
        return *this;
    }

    std::size_t Conv2d::workspaceBytes() const noexcept { return _workspace ? _workspace->bytes : 0; }
}
