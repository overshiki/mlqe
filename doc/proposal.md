# MLQE: A Quantum Extension for ML-like Languages

## Proposal Document (v0.1)

**Author:** overshiki  
**Date:** 2026-04-17  
**Project:** mlqe — ML Quantum Extension

---

## 1. Motivation

Quantum computing is rapidly evolving from theoretical research into practical software engineering. However, most existing quantum programming frameworks (e.g., Qiskit, Cirq, Quipper) are hosted in general-purpose languages (Python, Haskell) and treat quantum constructs as foreign libraries rather than first-class language citizens.

We propose **MLQE**: a domain-specific quantum extension built on top of the **Caml-Light** syntax and semantics. By grounding our design in the ML family—renowned for its strong static typing, pattern matching, and expressive type systems—we aim to create a language where quantum resources (qubits, gates, channels) are natively typed, safely scoped, and seamlessly composable with classical functional programs.

## 2. Design Goals

| Goal | Description |
|------|-------------|
| **Native Integration** | Quantum types and operations are first-class constructs, not external library calls. |
| **Type Safety** | The type system enforces linearity constraints on qubits and compatibility constraints on gates. |
| **Semantic Clarity** | The operational semantics extends Caml-Light’s small-step evaluation with a quantum memory (quantum heap). |
| **Multi-Level Abstraction** | Support circuit-level programming (gates), density-matrix semantics (channels), and pulse-level control. |
| **Interoperability** | Programs can be compiled to standard intermediate representations (e.g., OpenQASM) or simulated classically. |

## 3. Background: Caml-Light Foundation

Caml-Light provides a minimal yet complete ML core:
- **Expressions:** variables, constants, functions, `let` / `let rec`, `if-then-else`, tuples, lists.
- **Types:** polymorphic type inference with base types (`int`, `float`, `bool`, `string`), product types, and user-defined algebraic data types.
- **Pattern Matching:** `match … with` with exhaustiveness checking.
- **Evaluation:** Call-by-value, statically scoped, garbage-collected.

MLQE will conservatively extend this core. All valid Caml-Light programs remain valid MLQE programs.

## 4. Language Extensions

### 4.1 Quantum Base Types

MLQE extends the Caml-Light type system with five new **primitive types**, treated as built-ins alongside `int`, `float`, `bool`, and `string`:

```ocaml
qubit        (* A single qubit in a pure state *)
cline        (* A hardware control line, e.g. XY drive or Z flux line *)
'n gate      (* A quantum gate operating on n qubits *)
'n channel    (* A quantum channel: a CPTP map on n qubits for simulation *)
'n pulse      (* A pulse-level operation on n control lines *)
```

**Remarks:**
- `qubit` and `cline` are *primitive base types* and *linear* resources. A `qubit` is the quantum data; a `cline` is the hardware control line that manipulates it.
- `gate`, `channel`, and `pulse` are **arity-indexed primitive type constructors** (like `list` or `ref` in Caml-Light). The `'n` parameter is a type-level natural number, checked by the type checker.
- `channel` specifically denotes a **quantum channel** in the sense of quantum information theory (a completely positive trace-preserving map), not a hardware control line. This distinction is crucial for multi-level semantics: channels are used for simulation-level noise modeling, while `cline`s are used for pulse-level device control.

### 4.2 Qubit Literals and Allocation

```ocaml
(* Allocate a fresh qubit in the |0⟩ state *)
let q = qalloc () in
...

(* Allocate an n-qubit register *)
let qs = qalloc_n <n> () in
...
```

Qubits are allocated from an implicit quantum heap maintained by the runtime. Classical values (e.g., booleans) can be lifted into qubits:

```ocaml
let q = qlift false in  (* |0⟩ *)
```

### 4.3 Quantum Definitions (`qdef`)

New gates and channels are declared at the top level using a single keyword, **`qdef`**, deliberately modeled on ML datatype constructor declarations. At the expression level, gates and channels are applied with ordinary function-application syntax—no extra keyword is required:

```ocaml
(* Abstract gate declarations *)
qdef hadamard : 1 gate
qdef cnot     : 2 gate
qdef swap     : 2 gate
qdef phase    of float : 1 gate

(* Abstract channel declarations *)
qdef depolarize of float : 'n channel
qdef bit_flip   of float : 'n channel
qdef amp_damp   of float : 'n channel

(* Concrete gate definitions *)
qdef bell     = hadamard @ cnot
qdef toffoli  = controlled @ controlled @ cnot
qdef ghz_prep = hadamard @ (cnot * id) @ (id * cnot)

(* Concrete channel definitions *)
qdef noisy_h  = hadamard @ depolarize(0.01)
```

**Why this syntax?**
- It mirrors the familiar `type t = Foo of int | Bar` style of Caml-Light.
- `qdef` is the **single** top-level declaration keyword for gates, quantum channels, and pulses. Expression-level application uses ordinary ML function-call syntax; the type checker distinguishes quantum operations by looking them up in the quantum environment.

**Quantum expressions** (the right-hand side of `=`) form a small first-class sub-language shared by gates, channels, and pulses:

```ocaml
q_expr ::= name
         | q_expr @ q_expr           (* sequential composition *)
         | q_expr * q_expr           (* tensor product *)
         | id                        (* identity *)
         | name(classical_expr)      (* parameterized gate/channel/pulse *)
```

This separation lets the compiler extract static circuit structure from definitions without analyzing general function calls.

The AST introduces a dedicated node for definitions. Gate and channel applications are parsed as ordinary function applications (`EApp`), but the type checker may rewrite them into distinct quantum AST nodes for backend consumption:

```haskell
data Expr = ... 
          | EApp Expr Expr            -- ordinary function application
          | EQGate Name Expr          -- gate application (type-checker insertion)
          | EQChannel Name Expr       -- channel application (type-checker insertion)
          | EQPulse Name Expr         -- pulse application (type-checker insertion)

data Decl = ...
          | DQDef Name (Maybe TypeExpr) QExpr   -- abstract or concrete decl
```

### 4.4 Simulation-Level Definitions

MLQE is designed for multi-level usage: the same source program should be simulable classically, optimizable at the circuit level, and eventually compilable to quantum hardware. While the circuit-level definitions in §4.3 describe *topology*, classical simulation requires the underlying linear-algebraic representations. MLQE therefore allows gates and channels to be defined by explicit matrices alongside circuit-level compositions.

**Primitive simulation types.** Two new primitive types are introduced for simulation:

```ocaml
complex       (* complex number, represented as float * float *)
'm 'n matrix  (* m×n matrix of complex numbers *)
```

**Gate definition by unitary matrix.** A gate can be defined by an explicit unitary matrix using the `unitary` keyword:

```ocaml
qdef my_gate : 1 gate = unitary [|
  [|complex 1.0 0.0; complex 0.0 0.0|];
  [|complex 0.0 0.0; complex 0.0 1.0|]
|]
```

For parameterized gates, the parameter is bound explicitly in a function abstraction:

```ocaml
qdef phase_shift of float : 1 gate = unitary (fun phi ->
  [|
    [|complex 1.0 0.0;  complex 0.0 0.0|];
    [|complex 0.0 0.0;  cexp (0.0, phi)|]
  |]
)
```

**Channel definition by Kraus operators.** A quantum channel is defined by its Kraus operator representation using the `kraus` keyword:

```ocaml
qdef bit_flip of float : 1 channel = kraus (fun p ->
  let a = csqrt (complex (1.0 -. p) 0.0) in
  let b = csqrt (complex p 0.0) in
  [|
    [|
      [|a; complex 0.0 0.0|];
      [|complex 0.0 0.0; a|]
    |];
    [|
      [|complex 0.0 0.0; b|];
      [|b; complex 0.0 0.0|]
    |]
  |]
)
```

Each element of the outer array is a Kraus operator (a square matrix). The simulator validates that the Kraus operators satisfy the completeness relation Σᵢ Kᵢ† Kᵢ = I.

**Multi-level interoperability.** A gate defined at the matrix level can be used in circuit-level compositions:

```ocaml
qdef my_gate : 1 gate = unitary [| ... |]
qdef circuit = my_gate @ cnot
```

The compiler chooses the appropriate representation based on the backend:
- For **classical simulation**, it uses the explicit matrix or Kraus operators.
- For **circuit extraction** or **hardware compilation**, it treats the gate as an opaque primitive (unless a circuit decomposition is also provided via a separate `qdef` body).

**Why separate levels?**
- **Circuit level** (`qdef bell = hadamard @ cnot`) is backend-agnostic and optimizable.
- **Matrix level** (`unitary [...]`, `kraus [...]`) is required for classical simulation and noise analysis.
- **Pulse level** (§4.9) is hardware-specific. Keeping the levels distinct allows the same high-level algorithm to be simulated, optimized, and executed on different targets without changing its source code.

### 4.5 Quantum Gates

Once a gate is declared with `qdef`, it is applied using ordinary function-application syntax:

```ocaml
hadamard q
cnot (q1, q2)
phase 0.5 q
my_custom_gate (q1, q2, q3)
```

The parser does not need a special keyword for gate application; it parses these exactly like ordinary function calls. The **type checker** looks up the function name in the quantum environment: if it is a registered gate (e.g., `hadamard : 1 gate`), the application is treated as a quantum primitive. If it is an ordinary function, it receives standard functional typing. This avoids syntactic clutter and keeps quantum code visually close to classical ML.

Because `qubit` is a linear resource, the type checker ensures that the operand is consumed exactly once. Multi-qubit gates take tuple operands, and the returned value has the same shape:

```ocaml
let bell_state (q1, q2) =
  let q1'  = hadamard q1 in
  let (q1'', q2'') = cnot (q1', q2) in
  (q1'', q2'')
```

### 4.6 Measurement

Measurement is an effectful, probabilistic operation that collapses a qubit to a classical bit:

```ocaml
val measure : qubit -> bool * qubit
```

The returned `qubit` is in the post-measurement state (either |0⟩ or |1⟩). A destructive measurement variant discards the qubit:

```ocaml
val measure_discard : qubit -> bool
```

To collect multiple measurements:

```ocaml
let (b, q') = measure q in
let reg = creg_set reg 0 b in
```

### 4.7 Quantum Channels (Open Systems)

Channels are first-class quantum primitives at the same abstraction level as gates. They are declared with `qdef` and applied with ordinary function-call syntax:

```ocaml
qdef depolarize of float : 'n channel
qdef bit_flip   of float : 'n channel

let noisy_hadamard q =
  let q' = hadamard q in
  depolarize 0.01 q'
```

Because the type checker recognizes `depolarize` as a channel from the quantum environment, it can treat the application exactly like a gate application when building the quantum execution graph—only the underlying semantics differ (unitary vs. completely-positive trace-preserving map).

Channels may also be composed in `qdef` bodies:

```ocaml
qdef noise_model = depolarize(0.01) @ bit_flip(0.005)
```

Like gates, they consume and return qubit operands linearly. The type checker ensures that a channel application is applied to the correct number of `qubit`s and that channel composition (`@`) is well-typed with respect to arity.

### 4.8 Quantum Conditionals

MLQE does **not** introduce a separate `qif` keyword. The ordinary `if-then-else` syntax is used for both classical and quantum control flow; the compiler distinguishes the two based on the type of the condition:

```ocaml
(* Classical branch: condition has type bool *)
if b then e1 else e2

(* Quantum branch: condition has type qubit *)
if q then e1 else e2
```

When the condition is a `qubit`, the type checker rewrites the branch into a controlled-unitary circuit (or raises an error if the branches are not valid quantum operations). This preserves syntactic uniformity and lets the type system drive semantics.

### 4.9 Pulse-Level Control

At the lowest abstraction level, MLQE treats **pulses** as first-class quantum primitives on par with gates and channels. Pulses operate on **control lines** (`cline`)—e.g., the XY drive line and Z flux line of a superconducting qubit—rather than directly on qubits. They are declared with `qdef` and applied with ordinary function-call syntax:

```ocaml
(* Hardware control lines for a superconducting qubit *)
qdef xy : cline
qdef z  : cline

(* Pulse primitives *)
qdef drag of float * float * float : 1 pulse
qdef gaussian of float * float     : 1 pulse
qdef square of float * float       : 1 pulse
```

A pulse is applied to a control line just as a gate is applied to a qubit:

```ocaml
let apply_drag xy_line =
  drag (0.5, 0.1, 0.0) xy_line
```

**Why control lines?** In hardware control, a qubit is manipulated through physical control lines (microwave XY, flux Z, etc.). A pulse is an analog signal sent down a control line; it does not act on the abstract `qubit` type directly. Using a separate `cline` type accurately reflects laboratory practice and allows the compiler to perform hardware-aware scheduling and calibration.

**Pulse composition.** Pulses can be sequenced (`@`) and run in parallel (`*`) just like gates and channels, because they share the same `q_expr` sub-language:

```ocaml
qdef xy_plus_z = drag (0.5, 0.1, 0.0) * gaussian (0.3, 0.05)
```

**Multi-level translation.** The compiler can lower a high-level gate into calibrated pulses on specific control lines:

```ocaml
qdef hadamard : 1 gate
qdef hadamard_impl =
  drag (pi/2, 0.1, 0.0) xy @ square (pi, 0.0) z
```

Here `hadamard` is the abstract gate seen by the algorithm writer, while `hadamard_impl` is the pulse-level decomposition used by the control backend. Because all three levels share the same declaration keyword (`qdef`) and composition operators (`@`, `*`), moving between abstraction layers is syntactically seamless.

## 5. Type System Considerations

### 5.1 Linearity

The most critical extension is **linear typing for qubits**. We sketch two possible approaches:

1. **Sublanguage Restriction:** Qubits may only appear in contexts that are syntactically linear (similar to Quipper’s `Circ` monad or Linear Haskell’s `Ur` / `Lin` distinction).
2. **Full Linear Types:** Integrate a linear type system à la Idris 2 or Linear Haskell, marking qubit-related functions with multiplicity annotations.

For the first version, we favor Approach 1 (sublanguage) for implementation simplicity, with a long-term goal of Approach 2.

### 5.2 Arity Checking and Lightweight Dependent Types

The declaration `qdef hadamard : 1 gate` is more than a simple type annotation: it is a **lightweight dependent type**. The numeral `1` is a *type-level natural number* that indexes the primitive type constructor `gate`. In full generality `gate` is an *arity-indexed type family*

```
gate : ℕ → ★
```

so that `hadamard` has type `1 gate`, `cnot` has type `2 gate`, and a hypothetical three-qubit gate would have type `3 gate`. The same indexing applies to channels:

```
channel : ℕ → ★
```

**Why this matters:**
- **Static circuit verification.** When the type checker sees `cnot (q1, q2)`, it looks up `cnot` in the quantum environment, obtains the type `2 gate`, and therefore expects a 2-tuple of `qubit`s. Supplying a single qubit (`cnot q1`) is a *type error* at compile time, not a runtime failure.
- **Composition safety.** In a `qdef` body such as `hadamard @ cnot`, the type checker verifies that the output arity of the left-hand side matches the input arity of the right-hand side (or, for tensor product `*`, that the arities add). This prevents ill-formed circuits from being defined in the first place.
- **No runtime overhead.** The natural-number index is a *phantom* type: it exists only during type checking and is erased before execution. The simulator or quantum backend never sees the numeral `1` or `2`; it only receives the gate name and the list of qubit operands.

**Surface syntax vs. full dependent types.**
MLQE does not require the programmer to write explicit proof terms or use a fully dependent type system à la Idris or Agda. The numerals `1`, `2`, `3` … are parsed as *type-level literals* (or, in the Haskell implementation, promoted into a Peano-naturals kind). This gives us the safety benefits of dependent types for a very specific domain—quantum circuit topology—while keeping the surface syntax as simple as `qdef cnot : 2 gate`.

For the first implementation we can encode `ℕ` as a simple phantom type or GADT in the compiler:

```haskell
data Nat = Z | S Nat
type One   = S Z
type Two   = S One
type Three = S Two
```

or, more directly, as an integer carried in the type-checker’s environment. Either way, the programmer writes only the numeral, and the compiler enforces arity-correctness statically.

## 6. Operational Semantics (Sketch)

We extend Caml-Light’s small-step operational semantics with a **quantum configuration**:

```
⟨e, σ, ρ⟩ ⟶ ⟨e', σ', ρ'⟩
```

where:
- `e` is the expression being evaluated,
- `σ` is the classical store (variable environment),
- `ρ` is the quantum state (a density matrix over allocated qubit indices).

Key reduction rules:
- **QAlloc:** extends `ρ` with a new qubit in |0⟩.
- **Apply(g, q⃗):** updates `ρ` via unitary conjugation `U_g · ρ · U_g†`.
- **Measure(q):** projects `ρ` onto the computational basis for qubit `q`, yielding a classical bit and a collapsed `ρ'`.
- **Channel(c, q⃗):** applies the Kraus operators of `c` to `ρ`.

## 7. Implementation Plan

### Phase 1: Parser & AST (Weeks 1–3)
- Extend a Caml-Light parser with quantum keywords (`qubit`, `qdef`, `measure`, `qalloc`).
- Define an AST that separates classical and quantum expressions.

### Phase 2: Type Checker (Weeks 4–6)
- Implement linearity checking for qubit variables.
- Add phantom-type arity checking for gates and channels.

### Phase 3: Interpreter / Simulator (Weeks 7–9)
- Build a classical simulator using dense matrix representations (initially for small qubit counts, ≤ 8–10).
- Support `qalloc`, `apply`, `measure`, and basic channels.

### Phase 4: Surface Syntax & Examples (Weeks 10–12)
- Write standard quantum algorithms in MLQE: Bell state, teleportation, Deutsch-Jozsa, Grover’s search.
- Produce a small standard library of gates and channels.


## 8. Example Program

```ocaml
(* Gate declarations *)
qdef hadamard : 1 gate
qdef cnot     : 2 gate

(* Bell state preparation and measurement *)
let bell () =
  let q1 = qalloc () in
  let q2 = qalloc () in
  let q1 = hadamard q1 in
  let (q1, q2) = cnot (q1, q2) in
  let (b1, q1) = measure q1 in
  let (b2, q2) = measure q2 in
  (b1, b2)
in
bell ()
```

## 9. Open Questions

1. Should measurement be a pure probabilistic operation, or should we expose a probabilistic monad (`Quantum 'a`) to the programmer?
2. How should we handle classical control flow dependent on measurement outcomes (feed-forward)? Should `if` be extended to qubit-conditioned branches?
3. What is the best representation for the quantum state in the simulator—dense matrices, tensor networks, or stabilizer tableaux (for Clifford circuits)?
4. Should pulse-level constructs be part of the core language, or provided as an external DSL / library?

## 10. Conclusion

MLQE seeks to bridge the gap between the elegant, type-safe world of ML and the emerging domain of quantum software. By extending Caml-Light with first-class qubits, gates, channels, and (eventually) pulse control, we hope to provide a pedagogically clear, statically safe, and practically useful quantum programming environment.

We await your decision before proceeding to implementation.

---

*End of Proposal v0.1*
