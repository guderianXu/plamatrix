#include <iostream>
#include <plamatrix/tensor.h>

int main()
{
    namespace pm = plamatrix;
    const auto device = pm::isAvailable(pm::kCUDA, pm::kFloat32) ? pm::kCUDA : pm::kCPU;
    auto source = pm::full({4}, 2, pm::TensorOptions().device(device));
    pm::TensorBatch graph;
    auto x = graph.input(source);
    auto y = graph.add(x, x);
    auto mask = graph.lt(x, y);
    auto job = graph.submit({graph.where(mask, graph.mul(y, x), x), mask});
    source.fill_(99);                                // submit() has completed the input snapshot.
    auto output = job.wait()[0].cpu();               // CUDA completion and errors are observed here.
    std::cout << output.sum().item<float>() << '\n'; // 32
}
