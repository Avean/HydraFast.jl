# Head counting shared by stretch_scan.jl, two_heads.jl and gallery.jl.

"""
    regions(g, mask; fmin=0.01) -> [(area fraction, unit direction of the centroid)], sorted

Connected face regions (shared edges) of `mask` with at least `fmin` of the area.
"""
function regions(g::Geo, mask::AbstractVector{Bool}; fmin=0.01)
    M = length(mask)
    seen = falses(M)
    Atot = sum(g.A0)
    regs = Tuple{Float64,Vector{Float64}}[]
    for k in 1:M
        (mask[k] && !seen[k]) || continue
        area = 0.0
        c = zeros(3)
        stack = [k]
        seen[k] = true
        while !isempty(stack)
            f = pop!(stack)
            area += g.A0[f]
            c .+= g.A0[f] .* g.dir[f, :]
            for h in g.adj[f]
                if mask[h] && !seen[h]
                    seen[h] = true
                    push!(stack, h)
                end
            end
        end
        area / Atot ≥ fmin && push!(regs, (area / Atot, norm(c) > 0 ? normalize(c) : c))
    end
    return sort!(regs; by=first, rev=true)
end

"""
    classify(g, ψ) -> (kind, number of high regions, their areas, angle between the two largest)

Threshold at the mid-range of ψ. Kinds: "uniform low/high" (range < 0.3), "large patch" (more
than 60 % of the area high), "belt" (one high region and ≥ 2 low regions of ≥ 5 % each: a ring
or a network around the sphere), "1 head" (one high region, polarisation ≥ 0.3), "1 region, P x"
(one non-polar high region, e.g. two heads joined by a bridge), "n heads" (n separate high
regions of ≥ 1 % each).
"""
function classify(g, ψ)
    lo, hi = extrema(ψ)
    hi - lo < 0.3 && return (mean(ψ) > 0.5 ? "uniform high" : "uniform low"), 0, Float64[], NaN
    thr = (lo + hi) / 2
    hreg = regions(g, ψ .> thr)
    lreg = regions(g, ψ .<= thr; fmin=0.05)
    areas = [r[1] for r in hreg]
    ang = length(hreg) ≥ 2 ? rad2deg(acos(clamp(dot(hreg[1][2], hreg[2][2]), -1, 1))) : NaN
    above = sum(g.A0[ψ .> thr]) / sum(g.A0)
    above > 0.6 && return "large patch", length(hreg), areas, ang
    n = length(hreg)
    if n == 1
        length(lreg) ≥ 2 && return "belt", 1, areas, ang
        w = g.A0 .* (ψ .- lo)
        P = norm(vec(sum(w .* g.dir; dims=1))) / sum(w)
        return (P ≥ 0.3 ? "1 head" : @sprintf("1 region, P %.2f", P)), 1, areas, ang
    end
    return "$n heads", n, areas, ang
end
