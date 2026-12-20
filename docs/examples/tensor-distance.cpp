#include <iostream>
#include <plamatrix/tensor.h>

int main()
{
    namespace pm = plamatrix;
    const auto device = pm::isAvailable(pm::kCUDA, pm::kFloat32) ? pm::kCUDA : pm::kCPU;
    pm::TensorStream queue(device);
    const auto options = pm::TensorOptions().dtype(pm::kFloat32).device(pm::kCPU);
    float rows[] = {0, 0, 3, 4, 1, 0};
    const auto host = pm::from_blob(rows, {3, 2}, options);
    auto targets = device == pm::kCUDA ? queue.transfer(host, device).wait()[0] : host;
    auto query = pm::zeros({1, 2}, targets.options());
    auto search = queue.nearest2(query, targets, pm::DistanceMetric::SquaredL2, true);
    auto output = search.wait(); // forward distances, indices, reverse distances, indices
    const auto ids = output[1].cpu();
    const auto* index = ids.data_ptr<pm::Index>();
    std::cout << index[0] << ' ' << index[1] << '\n'; // 0 2
    return index[0] == 0 && index[1] == 2 ? 0 : 1;
}
