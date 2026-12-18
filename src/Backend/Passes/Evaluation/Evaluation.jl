#= /*
* This file is part of OpenModelica.
*
* Copyright (c) 1998-2026, Open Source Modelica Consortium (OSMC),
* c/o Linköpings universitet, Department of Computer and Information Science,
* SE-58183 Linköping, Sweden.
*
* All rights reserved.
*
* THIS PROGRAM IS PROVIDED UNDER THE TERMS OF AGPL VERSION 3 LICENSE OR
* THIS OSMC PUBLIC LICENSE (OSMC-PL) VERSION 1.8.
* ANY USE, REPRODUCTION OR DISTRIBUTION OF THIS PROGRAM CONSTITUTES
* RECIPIENT'S ACCEPTANCE OF THE OSMC PUBLIC LICENSE OR THE GNU AGPL
* VERSION 3, ACCORDING TO RECIPIENTS CHOICE.
*
* The OpenModelica software and the OSMC (Open Source Modelica Consortium)
* Public License (OSMC-PL) are obtained from OSMC, either from the above
* address, from the URLs:
* http://www.openmodelica.org or
* https://github.com/OpenModelica/ or
* http://www.ida.liu.se/projects/OpenModelica,
* and in the OpenModelica distribution.
*
* GNU AGPL version 3 is obtained from:
* https://www.gnu.org/licenses/licenses.html#GPL
*
* This program is distributed WITHOUT ANY WARRANTY; without
* even the implied warranty of MERCHANTABILITY or FITNESS
* FOR A PARTICULAR PURPOSE, EXCEPT AS EXPRESSLY SET FORTH
* IN THE BY RECIPIENT SELECTED SUBSIDIARY LICENSE CONDITIONS OF OSMC-PL.
*
* See the full OSMC Public License conditions for more details.
*
*/ =#

"""
    Evaluation

OMJLIR expressions as values, for the passes that reason about them (index reduction's
differentiation and state selection): built with their zero and one terms dropped and their
literals folded (algebra.jl), their elements and fields picked (elements.jl), a call inlined as
the expression its function's algorithm computes (inline.jl), evaluated at the start values
(evaluate.jl), and a function's algorithm run on numbers (interpret.jl). Best effort: `nothing`
where a value is not known.
"""
module Evaluation

import ..OMJLIR
import ..expressionLargerThan
import ..sliceElement
import ...isTunableParameter
const IR = OMJLIR

"A step from a value to a part of it: a record's field by its name, an array's element by its indices."
const Step = Union{Symbol, Vector{Int}}

"The steps from a value to one of its scalars (`[:T, [1, 2]]` of `R.T[1,2]` in `R`; none for a scalar itself)."
const Path = Vector{Step}

"A flat value (interpret.jl): its scalars by their paths (`[]` a scalar, `[[i, j]]` an array's element, `[:f]` a record's field)."
const FlatValue = Dict{Path, Float64}

include("algebra.jl")
include("elements.jl")
include("inline.jl")
include("shapes.jl")
include("evaluate.jl")
include("interpret.jl")

end # Evaluation
