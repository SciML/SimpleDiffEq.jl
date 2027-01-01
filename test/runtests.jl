using SciMLTesting

# JLArrays 0.5 uses PoCL, whose stable i686 binary lacks SPIR-V support.
if Sys.islinux() && Sys.ARCH === :i686 && current_group() != "QA"
    activate_group_env(joinpath(@__DIR__, "core32"))
end

run_tests()
