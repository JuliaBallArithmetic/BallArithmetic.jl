using BallArithmetic
using BallArithmetic.NumericalTest
using Documenter
using DocumenterCitations

bib = CitationBibliography(
    joinpath(@__DIR__, "src", "refs.bib");
    style = :numeric
)

DocMeta.setdocmeta!(BallArithmetic, :DocTestSetup, :(using BallArithmetic);
    recursive = true)

makedocs(;
    plugins = [bib],
    modules = [BallArithmetic, NumericalTest],
    warnonly = [:missing_docs],
    authors = "Luca Ferranti, Isaia Nisoli",
    repo = Documenter.Remotes.GitHub("JuliaBallArithmetic", "BallArithmetic.jl"),
    sitename = "BallArithmetic.jl",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://juliaballarithmetic.github.io/BallArithmetic.jl/",
        edit_link = "main",
        assets = String["assets/citations.css"]
    ),
    pages = [
        "Home" => "index.md",
        "Matrix Decompositions" => "decompositions.md",
        "SVD" => "svd.md",
        "Eigenvalues" => "eigenvalues.md",
        "Linear Systems" => "linearsystems.md",
        "Discrete Fourier Transform" => "fft.md",
        "API" => [
            "Overview" => "API.md",
            "Core Types" => "api/core.md",
            "Arithmetic & Rounding" => "api/arithmetic.md",
            "Norm Bounds & Matrix Classes" => "api/normbounds.md",
            "Matrix Decompositions" => "api/decompositions_api.md",
            "Linear Systems" => "api/linearsystems.md",
            "Eigenvalues & SVD" => "api/eigenvalues.md",
            "Algorithm Steps" => "api/internals.md",
            "NumericalTest" => "api/numericaltest.md"
        ],
        "Changes in 0.4.0" => "changes.md",
        "References" => "references.md"
    ])

deploydocs(;
    repo = "github.com/JuliaBallArithmetic/BallArithmetic.jl.git",
    devbranch = "main")
