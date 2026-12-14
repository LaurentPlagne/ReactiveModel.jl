module ReadmeTests
using Test

# Execute the actual package snippets in order, without installing packages or
# bringing JuMP into the standalone test environment.
module Client end

@testset "README dispatch and retained results" begin
    readme = read(joinpath(@__DIR__, "..", "README.md"), String)
    blocks = [m.captures[1] for m in eachmatch(r"(?ms)^```julia\r?\n(.*?)^```", readme)]
    examples = filter(s -> startswith(s, "using ReactiveModel") || startswith(s, "sol = solve"), blocks)
    @test length(examples) == 2
    for code in examples
        Base.include_string(Client, code, "README.md")
    end
    @test Client.cost1 ≈ 4600
    @test Client.cost2 ≈ 6094
    @test Client.output ≈ [80.0, 20.0]
    close(Client.prob)
end
end
