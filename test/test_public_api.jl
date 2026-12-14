module PublicAPITests
using Test, ReactiveModel

module CompatibilityClient
using ReactiveModel
using ReactiveModel.Legacy
end

@testset "Public names and compatibility imports" begin
    rm = ReactiveModel
    @test Base.isexported(rm, :snapshot)
    @test Base.isexported(rm, Symbol("@model"))
    @test !Base.isexported(rm, :initialize!)
    @test !Base.isexported(rm, :variable_column)
    for name in names(rm)
        @test isdefined(rm, name)
        @test Base.Docs.hasdoc(rm, name)
    end
    for name in names(rm.Legacy)
        name === :Legacy && continue
        @test Base.ispublic(rm, name)
        @test !Base.isexported(rm, name)
        @test getproperty(CompatibilityClient, name) === getproperty(rm, name)
    end
end
end
