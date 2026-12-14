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
        "Balls and Ball Matrices" => "balls.md",
        "Rounding and What Is Proved" => "rounding.md",
        "Norm Bounds" => "norms.md",
        "Linear Systems" => "linearsystems.md",
        "Matrix Decompositions" => "decompositions.md",
        "Eigenvalues" => "eigenvalues.md",
        "SVD" => "svd.md",
        "Discrete Fourier Transform" => "fft.md",
        "BigFloat and Other Precisions" => "precisions.md",
        "Two-Limb Ball Matrices" => "twolimb.md",
        "API" => [
            "Overview" => "API.md",
            "Core Types" => "api/core.md",
            "Arithmetic & Rounding" => "api/arithmetic.md",
            "NumericalTest" => "api/numericaltest.md",
            "Norm Bounds & Matrix Classes" => "api/normbounds.md",
            "Linear Systems" => "api/linearsystems.md",
            "Matrix Decompositions" => "api/decompositions_api.md",
            "Eigenvalues & SVD" => "api/eigenvalues.md",
            "Algorithm Steps" => "api/internals.md"
        ],
        "Changes" => "changes.md",
        "References" => "references.md"
    ])

deploydocs(;
    repo = "github.com/JuliaBallArithmetic/BallArithmetic.jl.git",
    devbranch = "main")
