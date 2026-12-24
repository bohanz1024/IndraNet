// A stateful, branched program that cannot be reconstructed as a decoder.
#include "tests.h"

#include "model/graph/program.h"
#include "tfi/graph.h"

namespace {

const std::string program = R"({
    "format":"tfi.program", "version":2,
    "values":[
        {"op":"param","name":"w","dtype":"f32","shape":[2,2],"inputs":[],"attrs":{}},
        {"op":"input","name":"x","dtype":"f32","shape":[-1,2],"inputs":[],"attrs":{}},
        {"op":"state","name":"h","dtype":"f32","shape":[2],"inputs":[],"attrs":{}},
        {"op":"linear","name":"a","dtype":"f32","shape":[-1,2],"inputs":[1,0],"attrs":{}},
        {"op":"linear","name":"b","dtype":"f32","shape":[-1,2],"inputs":[1,0],"attrs":{}},
        {"op":"activate","name":"gate","dtype":"f32","shape":[-1,2],"inputs":[3],"attrs":{"activation":"relu2"}},
        {"op":"multiply","name":"p","dtype":"f32","shape":[-1,2],"inputs":[5,4],"attrs":{}},
        {"op":"add","name":"","dtype":"f32","shape":[-1,2],"inputs":[6,2],"attrs":{}},
        {"op":"last","name":"","dtype":"f32","shape":[2],"inputs":[7],"attrs":{}},
        {"op":"identity","name":"y","dtype":"f32","shape":[-1,2],"inputs":[7],"attrs":{}}
    ], "outputs":{"out":9}, "state":{"h":8}
})";

const std::string separate = program.substr(0, program.size() - 1) + R"(,"schedule":{
    "last_use":[4,4,7,5,6,6,7,9,10,10],
    "groups":[-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
    "kernels":["param","input","state","linear","linear","activate","multiply","add","last","identity"]
}})";

const ActivationCache weights{{"w", Tensor({2, 2}, {1, 0, 0, 1})}};
const ActivationCache state{{"h", Tensor({2}, {2, -1})}};
const GraphInputs inputs{{"x", Tensor({2, 2}, {-2, 1, 1, 3})}};

}  // namespace

void test_graph() {
    verify_graph_program(program);
    const auto fast = detail::bind_graph(json::parse(program));
    CHECK(fast.values[3].group == 3 && fast.values[4].group == 3 && fast.values[6].glu && fast.values[9].view);
    const auto plain = detail::bind_graph(json::parse(separate));
    CHECK(plain.values[3].group == -1 && !plain.values[6].glu && !plain.values[9].view);

    auto reject = [](std::string text, const std::string& from, const std::string& to) {
        text.replace(text.find(from), from.size(), to);
        CHECK_THROWS(verify_graph_program(text));
    };
    reject(program, R"("name":"b")", R"("name":"a")");
    reject(program, R"("op":"last")", R"("op":"unknown")");
    reject(program, R"("version":2)", R"("version":2,"version":2)");
    reject(program, R"("dtype":"f32")", R"("dtype":"i64")");
    reject(program, R"("shape":[2,2])", R"("shape":[2,3])");
    reject(program, R"("inputs":[6,2])", R"("inputs":[6,7])");
    reject(program, R"("inputs":[6,2])", R"("inputs":[-1,2])");
    reject(program, R"("inputs":[6,2])", R"("inputs":[1e90,2])");
    reject(program, R"("h":8)", R"("h":7)");
    reject(separate, "[4,4,7,5", "[3,4,7,5");
    // A valid generic schedule cannot authorize an unrelated decoder binding.
    reject(separate, R"("schedule":)", R"("transformer":{"ports":{},"layers":[]},"schedule":)");
    reject(program, R"("version":2)", R"("version":2,"transformer":{"ports":{},"layers":[]})");
    reject(separate, "[-1,-1,-1,-1,-1", "[-1,-1,-1,3,-1");
    reject(separate, R"("last","identity")", R"("glu","identity")");

    const std::string histories = R"({"format":"tfi.program","version":2,"values":[
        {"op":"state","name":"k","shape":[-1],"inputs":[],"attrs":{},"dtype":"f32"},
        {"op":"state","name":"v","shape":[-1],"inputs":[],"attrs":{},"dtype":"f32"},
        {"op":"input","name":"x","shape":[-2],"inputs":[],"attrs":{},"dtype":"f32"},
        {"op":"concat","name":"","shape":[-3],"inputs":[0,2],"attrs":{"axis":0},"dtype":"f32"},
        {"op":"concat","name":"","shape":[-3],"inputs":[1,2],"attrs":{"axis":0},"dtype":"f32"}
    ],"outputs":{"key":3},"state":{"k":3,"v":4}})";
    verify_graph_program(histories);
    reject(histories, R"("v":4)", R"("v":1)");
    reject(histories, R"([1,2],"attrs")", R"([1,2,2],"attrs")");

    // Locally -2 means twice the length of x. It cannot stand for the
    // unrelated outer symbol -2 which was never passed into the branch.
    const std::string branch = R"({"format":"tfi.program","version":2,"values":[
        {"op":"input","name":"arg","shape":[-1],"inputs":[],"attrs":{},"dtype":"f32"},
        {"op":"concat","name":"","shape":[-2],"inputs":[0,0],"attrs":{"axis":0},"dtype":"f32"}
    ],"outputs":{"output":1},"state":{}})";
    const std::string local = R"({"format":"tfi.program","version":2,"values":[
        {"op":"input","name":"flag","shape":[],"inputs":[],"attrs":{},"dtype":"i64"},
        {"op":"input","name":"x","shape":[-1],"inputs":[],"attrs":{},"dtype":"f32"},
        {"op":"input","name":"y","shape":[-2],"inputs":[],"attrs":{},"dtype":"f32"},
        {"op":"cond","name":"","shape":[-2],"inputs":[0,1],"dtype":"f32","attrs":{"then":)" +
        branch + R"(,"else":)" + branch + R"(}}],"outputs":{"output":3},"state":{}})";
    CHECK_THROWS(verify_graph_program(local));

    CHECK_THROWS(GraphModel::from_json(program));
    CHECK_THROWS(GraphModel::from_json(program, {{"w", Tensor({2, 1})}}));
    const auto m = GraphModel::from_json(program, weights);
    CHECK_THROWS(m.forward(inputs));
    CHECK_THROWS(m.forward({{"x", IntTensor{{1, 2}, {1, 2}}}}, state));
    CHECK_THROWS(m.forward({{"x", Tensor({1, 3})}}, state));

    // An observation between a gate and its product splits their fusion.
    // Captures on either side of an edit must see the two different values.
    const auto gate = [](const auto& name) { return name == "gate"; };
    ActivationCache before, after;
    Hooks hooks;
    hooks.add_store(gate, before).add_intervention("gate", Intervention::scale(0.5f)).add_store(gate, after);
    const auto edited = m.forward(inputs, state, &hooks);
    check_close(before.at("gate"), Tensor({2, 2}, {0, 1, 1, 9}));
    check_close(after.at("gate"), Tensor({2, 2}, {0, .5f, .5f, 4.5f}));
    check_close(edited.outputs.at("out"), Tensor({2, 2}, {2, -.5f, 2.5f, 12.5f}));
    check_close(edited.state.at("h"), Tensor({2}, {2.5f, 12.5f}));
    const auto clean = m.forward(inputs, state);
    check_close(clean.outputs.at("out"), Tensor({2, 2}, {2, 0, 3, 26}));
    check_close(clean.state.at("h"), Tensor({2}, {3, 26}));
    check_close(GraphModel::from_json(separate, weights).forward(inputs, state).outputs.at("out"),
                clean.outputs.at("out"));
    Hooks unknown, missing, pattern, resize;
    unknown.add_intervention("w", Intervention::scale(0));
    missing.add("other", [](const auto&, auto&) {});
    pattern.add_pattern_rows(nullptr, {0}, [](const auto&, auto&) {});
    resize.add("x", [](const auto&, auto& x) { x.shape = {4}; });
    for (const auto* h : {&unknown, &missing, &pattern, &resize}) CHECK_THROWS(m.forward(inputs, state, h));

    int calls = 0;
    Hooks counter;
    counter.add("gate", [&](const auto&, auto&) { ++calls; });
    CHECK_THROWS(m.gradients(inputs, {{"out", Tensor({4})}}, state, &counter));
    CHECK(calls == 0);
    const auto gradients = m.gradients(inputs, {{"out", Tensor({2, 2}, 1.f)}}, state, &counter);
    CHECK(calls == 1);
    check_close(gradients.at("x"), Tensor({2, 2}, {0, 3, 3, 27}));
    check_close(gradients.at("h"), Tensor({2}, 2.f));
    check_close(gradients.at("w"), Tensor({2, 2}, {3, 9, 21, 84}));
}

void test_graph_gpu() {
    if (!detail::Gpu::create()) {
        std::printf("     (no GPU device: GPU path not tested)\n");
        return;
    }
    const auto before = device();
    const auto m = GraphModel::from_json(program, weights, WeightFormat::fp16);
    set_device(Device::Cpu);
    const auto expected = m.forward(inputs, state);
    set_device(Device::Gpu);
    const auto actual = m.forward(inputs, state);
    check_close(actual.outputs.at("out"), expected.outputs.at("out"));
    CHECK(m.half_counts().runs == 1 && m.half_counts().fell_back == 0);
    // Overflow at the grouped projections is retried before any observer.
    auto large = inputs;
    std::get<Tensor>(large.at("x")).data[0] = 70000;
    Hooks hooks;
    int seen = 0;
    hooks.add("a", [&](const auto&, auto& a) { ++seen; a.data[0] = 1.f; });
    const auto retried = m.forward(large, state, &hooks);
    CHECK(m.half_counts().runs == 2 && m.half_counts().fell_back == 1);
    CHECK(seen == 1);
    check_close(retried.outputs.at("out"), Tensor({2, 2}, {70002, 0, 3, 26}));

    // One parameter remains float32 because its values exceed the half
    // range. Its sibling remains eligible for a half-input product.
    const std::string mixed = R"({"format":"tfi.program","version":2,"values":[
        {"op":"param","name":"w","dtype":"f32","shape":[2,2],"inputs":[],"attrs":{}},
        {"op":"param","name":"wide","dtype":"f32","shape":[1,2],"inputs":[],"attrs":{}},
        {"op":"input","name":"x","dtype":"f32","shape":[-1,2],"inputs":[],"attrs":{}},
        {"op":"linear","name":"","dtype":"f32","shape":[-1,2],"inputs":[2,0],"attrs":{}},
        {"op":"linear","name":"","dtype":"f32","shape":[-1,1],"inputs":[2,1],"attrs":{}}
    ],"outputs":{"a":3,"b":4},"state":{}})";
    auto params = weights;
    params.emplace("wide", Tensor({1, 2}, {70000, 1}));
    auto model = GraphModel::from_json(mixed, std::move(params), WeightFormat::fp16);
    const auto result = model.forward(inputs);
    check_close(result.outputs.at("a"), std::get<Tensor>(inputs.at("x")));
    check_close(result.outputs.at("b"), Tensor({2, 1}, {-139999, 70003}));
    CHECK(model.half_counts().runs == 1 && model.half_counts().fell_back == 0);
    set_device(before);
}
