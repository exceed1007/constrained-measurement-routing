---
title: "Observability of Black-Box Routing Protocols under Dual Observation Constraints: A Multimodal Fisher-Information Framework with Submodular Observation Design"
---

# Abstract

Private routing protocols are opaque by design: specifications are unpublished, control traffic is encrypted, and the operator may neither capture payloads nor run sustained active probes. What remains observable is a sparse, heterogeneous record of behaviour — partial next-hop reports, sparse telemetry, threshold alarms in device logs. This paper asks the question that precedes inference: given a parametric family for the routing metric, how much can be learned about the protocol, and which observations should be collected? Naive sensitivity vanishes almost everywhere, because the routing table is piecewise constant in the parameters. We restore regularity with a Gibbs likelihood whose temperature absorbs tie-breaking, ECMP and mis-reporting, and propagate metric sensitivities through shortest-path trees with the envelope theorem. The resulting Fisher information is closed-form for structural, physical and semantic channels and additive across them. Observation-set design becomes Bayesian D-optimality over positive semidefinite information matrices, whose objective is monotone submodular: greedy selection carries a $(1-1/e)$ guarantee and a cost-aware density rule the knapsack bound. On ten ISP topologies and four metric families, the estimator tracks the Cramér–Rao bound once a continuous channel is present, the design beats topology-driven heuristics threefold, an anchored over-determined set absorbs 30% gross errors, and with explicit costs the density rule reaches 98–99.9% of the concave relaxation bound at up to 2.9 times the information per unit cost of a cost-blind greedy. All results are conditional on a stated family; selection among families is left open.

**Index Terms**—Network observability, private routing protocols, Fisher information, Cramér–Rao bound, submodular optimization, observation-set design, network tomography.

# I. Introduction

Operator networks that support critical missions — military tactical internets, industrial control backbones, satellite constellations — increasingly replace interoperable standards with bespoke routing protocols whose specifications are withheld and whose control traffic is encrypted [1]. A protocol that nobody can read is hard to attack, and a decision that depends on classified link state is hard to manipulate. The cost is that the network becomes a black box precisely where transparency matters most: when a routing loop appears, or a healthy link is silently avoided, the operator has neither packet-level evidence nor the protocol model a digital twin would require [2].

Two constraints act at once. The first is *endogenous*: the protocol is closed, so payload inspection and protocol reverse engineering [3] are unavailable. The second is *exogenous*: the measurement budget is limited — by bandwidth or spectrum, or by a policy ban on sustained probing. The two differ in origin but not in consequence: the admissible measurements are fixed, finite and costly to enlarge, and the probing dimension tomography normally exploits [4] is closed. We call this *constrained measurement*, a description of the scenario rather than a new class of systems: what defines the problem is an observation model — which measurements are admissible, at what cost and with what noise.

Existing work attacks the constraints separately: reverse engineering recovers syntax from plaintext traces [3], tomography infers link performance from end-to-end probes [4], and observability theory asks which states can be reconstructed from a given measurement set [5]. None is designed for the conjunction. Observability theory in particular assumes the decision rule is known up to numeric parameters, and that assumption separates two levels: at level (a) the functional form is known and only its parameters are unknown — the classical setting of identifiability, information and experiment design; at level (b) the form itself must be selected among competing families. This paper is about level (a): the family is stated in Section III-A and may come from the protocol's lineage, a prior study of a related version, or a deliberate commitment to a rich family. Level (b) is touched only by the two-family discrimination objective of Section IV-D; structure uncertainty is left as future work (Section VIII). We state the boundary at the outset because the strength of the results — closed-form information, a bound, a submodular guarantee — depends on it.

This paper takes the position that, before designing an inference algorithm, one should determine what the available observations can possibly reveal. We study the *observability* of the parameters of a private routing protocol under a multimodal but severely budgeted observation model, and make four contributions.

*First*, the obvious analysis fails: the routing table is piecewise constant in the parameters, so the classical Fisher information vanishes almost everywhere (Proposition 1), and routing inference has been confined to the linear additive case, where polyhedral structure restores regularity [6].

*Second*, modelling the router as a Gibbs sampler over candidate next hops — with a temperature that absorbs tie-breaking, ECMP spraying and mis-reporting — yields a closed-form routing Fisher information in which the sensitivity of a candidate path is the sum of per-link sensitivities along it, by the envelope theorem applied to the shortest-path distance (Lemma 1, Proposition 2); we also characterise when an observation carries no information.

*Third*, observation-set design becomes Bayesian D-optimality over additive per-observation information matrices: the objective is monotone submodular, greedy selection attains a $(1-1/e)$ fraction of the optimum, a lazy variant preserves the guarantee, and a cost-aware density rule has the knapsack bound. Because the channels differ by an order of magnitude in per-observation information and by a factor of thirty in coverage, the optimal plan mixes a few high-resolution physical measurements with many coarse structural ones.

*Fourth*, we give analytic gradients for the multimodal likelihood and a parameter-free consistency check on a partially observed routing tree, and we answer negatively whether a contamination model is needed at the volumes the design recommends: the protection lies in the *design*, an anchored, well-conditioned set absorbing up to 30% of its structural entries being wrong. A controlled experiment that varies only the number of structural observations shows that redundancy lowers the whole error curve while the ability to absorb gross errors comes from the complete design — the continuous anchor together with over-determination. With explicit costs, the density rule reaches 98–99.9% of the concave relaxation bound and up to 2.9 times the information per unit cost of a cost-blind greedy.

*First*, the obvious analysis fails: the routing table is piecewise constant in the parameters, so the classical Fisher information vanishes almost everywhere (Proposition 1), and routing inference has been confined to the linear additive case, where polyhedral structure restores regularity [6].

*Third*, observation-set design becomes Bayesian D-optimality over additive per-observation information matrices: the objective is monotone submodular, greedy selection attains a $(1-1/e)$ fraction of the optimum, a lazy variant preserves the guarantee, and a cost-aware density rule has the knapsack bound. Because the channels differ by an order of magnitude in per-observation information and by a factor of thirty in coverage, the optimal plan mixes a few high-resolution physical measurements with many coarse structural ones.

A boundary concerns the testbed. The four metric families of Section VII are publicly documented rules spanning the design space of deployed protocols, and the ten topologies are real ISP networks from the Internet Topology Zoo [7] — every network in the collection with 10 to 53 nodes, used in full by the design experiments and by fixed, paired subsets where the estimator is refitted. They are not claims about a particular classified protocol: what is claimed is a property of the observation model — how much information a given set of next-hop reports, telemetry readings and log events carries about the parameters of a routing rule — which depends on the graph and the family, not on whether the protocol is public. Public instances make the claim reproducible; the assumption that the deployed rule lies in the chosen family is level (a) above, and we return to its limits in Section VIII. Code, data and seeds that regenerate every table are released with the paper.

The remainder is organised as follows. Section II reviews related work, Section III introduces the protocol abstraction and observation channels, Section IV develops the observability analysis, Section V formulates and solves the design problem, Section VI presents the estimator, Section VII reports experiments, and Section VIII concludes.

# II. Related Work

**Observability and sensor placement.** Structural observability descends from the controllability duality of Liu *et al.* [5], and its dual question — which nodes to instrument — is solved by convex relaxation [8] or by exploiting submodularity [9]. Recent work carries the structural view to nonlinear dynamics, source inference, traffic sensor placement [10] and sensor placement with observability assurance [11]. All of these formulations presuppose a known state-space model. In our setting the model is the unknown object and the state is a discrete routing table, so observability must be posed for the *parameters of the decision rule* rather than for continuous state variables.

**Routing inference and network tomography.** Recovering IGP weights from observed forwarding is classical: end-to-end measurements constrain link weights only up to large equivalence classes [6]. Recent tomography relaxes the assumption of a known deterministic forwarding matrix — routing probabilities for non-deterministic routing [12], partial topology with dynamic routing [13], routing-oblivious estimation with a flow-based generative model [14], adaptive measurements under probabilistic routing [15] — and infers topology and link parameters jointly from end-to-end measurements [16]. These works accommodate non-standard routing for *performance estimation*, but the routing process remains a nuisance to be averaged over or learned around; none asks how much of the rule itself can be identified, or designs the observation set to identify it. In-band telemetry [17] raises the resolution of the physical channel without enlarging its coverage, and graph neural networks such as RouteNet-Erlang [18] and MAGNNETO [19] predict performance from topology and routing. They share our problem structure but predict performance rather than quantify identifiability, and take the routing configuration as a known input.

**Protocol reverse engineering and digital twins.** Protocol reverse engineering recovers message formats and field semantics from plaintext traffic [3], and a recent survey documents how far modern encryption has closed off payload-level inference [1]. Digital twin networks [2] would in principle supply the missing model, but they presuppose that the protocol is known or that a high-fidelity emulation exists — the very assumption that fails here.

**Submodular selection and Fisher-information design.** The greedy guarantee for monotone submodular maximisation is due to Nemhauser *et al.* [20]; its observation-selection instantiation to Krause and Guestrin [9] and Krause *et al.* [21]; the knapsack variant to Wolsey [22], with recent analyses revisiting the modified greedy for knapsack constraints [23] and randomised greedy for weakly submodular sensor selection [24]. D-optimal design is classical and Bayesian optimal design remains active [25]. The closest precedent is Fisher-information-based experiment design for network tomography [26], [27], which allocates effort over known paths to maximise information about link-level performance. We share the design logic — information matrix, D-optimality, greedy selection — but differ in the object inferred (the parameters of the decision rule that *generates* the forwarding table, not the link metrics it consumes), in the observation model (categorical next-hop reports whose hard-decision limit is non-differentiable, with telemetry and threshold events), and in the central step: the routing table is piecewise constant in $\theta$, so naive Fisher information vanishes, and Gibbs regularisation with envelope-theorem propagation is what makes it computable.

# III. System and Observation Model

## A. Componentised abstraction of a private routing protocol

Let the network be an undirected graph $G=(V,E)$ with $|V|=n$ and $|E|=m$. Each link $e\in E$ carries a feature vector $x_e\in\mathbb{R}^{d}$ of quantities a routing protocol may plausibly consume: one-way delay, loss probability, utilisation and received SNR. Deployed protocols decompose into neighbour discovery, metric evaluation, route advertisement, route storage and route selection. Only two blocks leave a trace an external observer can constrain: the metric evaluation, which maps $x_e$ to a scalar cost, and the selection rule, which turns costs into a forwarding table. Advertisement determines *when* the fixed point is reached, not *what* it is, and is irrelevant to steady-state observability. We therefore abstract the protocol as

$$ \mathcal{P}=(\theta,\,f_\theta),\qquad m_e = f_\theta(x_e), $$

where $m_e$ is the metric of link $e$ and $f_\theta$ belongs to a parametric family with parameter vector $\theta\in\Theta\subseteq\mathbb{R}^{d}$. Two points about (1) are assumptions. First, the functional form $f_\theta$ is known up to $\theta$ — the level-(a) assumption of Section I; whether the deployed rule belongs to the family is a modelling question, addressed only through the discrimination objective of Section IV-D. Second, the family is identifiable up to a positive scale, which is why the anchor below is fixed. The forwarding table is the fixed point of the selection rule,

$$ \mathrm{RT}_v(d)=\arg\min_{u\in N(v)}\big[m_{(v,u)}+D_\theta(u,d)\big], $$

$$ D_\theta(u,d)=\min_{\pi\in\Pi(u,d)}\sum_{e\in\pi}m_e, $$

where $N(v)$ is the neighbour set of $v$, $\Pi(u,d)$ is the set of paths from $u$ to $d$, and $D_\theta$ is the shortest-path distance under the induced metric. Equation (3) covers link-state, distance-vector and hybrid designs, which converge to the same fixed point. Ties are resolved by an unspecified rule (Section IV-B). Because a metric is defined only up to a positive scale, we set $w_{\mathrm{delay}}\equiv1$ and estimate the remaining $d-1$ components.

## B. Metric families

The abstraction is useful only if $f_\theta$ is rich enough to contain the protocols met in practice and restrictive enough that the parameters are interpretable. We use the four families of Table I, spanning the space from the textbook additive metric to a non-linear composite.

**TABLE I. Metric families used in the evaluation.** $d$, $l$, $u$, $s$ denote delay, loss, utilisation and SNR of a link; all features are normalised to $[0,1]$.

| Family | Expression | Free parameters | Motivated by |
|---|---|---|---|
| Additive linear | $m=w_1 d+w_2 l+w_3 u+w_4(1-s)$ | $w_2,w_3,w_4$ | OSPF / IS-IS style |
| Log-affine | $m=\sum_i w_i\log(1+x_i)$ | $w_2,w_3,w_4$ | saturating wireless metrics |
| Composite | $m=\big(w_1+w_2\frac{u}{1.05-u}\big)d+w_3\frac{l}{0.05}+w_4(1-s)$ | $w_2,w_3,w_4$ | EIGRP-style composite |
| Power law | $m=\sum_i w_i x_i^{p_i}$, $p=(1,\tfrac12,2,\tfrac32)$ | $w_2,w_3,w_4$ | heterogeneous exponents |

For every family the Jacobian $\nabla_\theta f_\theta(x_e)$ is available in closed form, which makes Section IV tractable. The additive family is the OSPF/IS-IS convention, log-affine captures saturating wireless metrics, composite reproduces the EIGRP style in which a base cost is inflated by utilisation, and power law covers heterogeneous exponents. All four are publicly documented rules, used as a reproducible testbed that spans the design space, not as claims about the protocol of any particular network (Section I).

## C. Multimodal observation channels

An observer in a constrained-measurement setting does not see $m$; it sees three kinds of by-product.

**Structural channel (S).** At a subset $V_S\subseteq V$ of routers the operator may read the installed next hop towards a set $D$ of destinations — the richest channel in coverage, the poorest in resolution, since a next hop is a categorical variable that aggregates all link metrics along the competing paths. A report is wrong with probability $\varepsilon$, in which case the reported neighbour is uniform over $N(v)$. With $p_n$ the Gibbs probability of neighbour $n$,

$$ p_n=\frac{\exp(-c_n/\tau)}{\sum_{u\in N(v)}\exp(-c_u/\tau)},\qquad c_n=m_{(v,n)}+D_\theta(n,d), $$

the reported distribution is the mixture

$$ \tilde p_n=(1-\varepsilon)\,p_n+\frac{\varepsilon}{|N(v)|}. $$

The temperature $\tau$ is not a fudge factor: it is the only place where ECMP spraying, tie-breaking and unmodelled policy enter, and it is calibrated once from a nominal protocol instance and then held fixed (Section III-D).

**Physical channel (P).** A fraction of links carries telemetry — timestamped probes, one-way-delay measurement or interface counters — from which the link metric can be estimated with error,

$$ y_e=m_e+\nu_e,\qquad \nu_e\sim\mathcal{N}(0,\sigma^2). $$

Physical observations are an order of magnitude more informative per sample than structural ones, but available on a small fraction of links.

**Semantic channel (M).** Device logs report threshold crossings: a maintenance alarm fires when the cost of a link exceeds a configured threshold $\kappa$. The report is a noisy indicator,

$$ \Pr[y_e=1]=(1-\delta)\,\sigma\!\left(\frac{m_e-\kappa}{s}\right)+\delta\left[1-\sigma\!\left(\frac{m_e-\kappa}{s}\right)\right], $$

with $\sigma(\cdot)$ the logistic function, slope $s$ and log-report error $\delta$. Semantic observations are cheap and widely available but informative only for links operating near the threshold — a property the analysis makes precise and which motivates cross-modal design.

The three channels are conditionally independent given $\theta$: instrumentation noise, logging error and reporting error have no common cause once $\theta$ is fixed. This assumption drives the design methodology.

## D. Calibration and assumptions

The noise scales $\tau$, $\sigma$, $\kappa$, $s$, $\delta$ and $\varepsilon$ are calibrated once, from the *nominal* protocol instance in which all metric weights equal one, and then held fixed. An operator knows the resolution of its telemetry and the error rate of its logs; holding the scales fixed is what lets the Fisher information depend on $\theta$ only through the mean response, the standard regularity condition of Cramér–Rao analysis.

Three assumptions deserve comment. We assume the routing fixed point is the unique shortest-path solution; non-additive or policy-constrained protocols still fit the framework, but $D_\theta$ must then be computed by the protocol's own algorithm and the envelope-theorem step of Section IV-B replaced by differentiation through that algorithm. We assume the feature vector $x_e$ is known; otherwise the features become nuisance parameters and the bound is marginalised, giving a Schur complement of the joint information matrix. We assume the three channels are conditionally independent; correlated logging and telemetry would require a joint covariance, which breaks the additive decomposition of Section V but not the submodularity argument, provided the joint information matrix remains block-additive per observation.

# IV. Observability Analysis

## A. Why naive sensitivity vanishes

**Proposition 1.** *Suppose the structural observation is modelled as a hard decision, $\Pr[a=v\mid \theta]=\mathbb{1}[v=\mathrm{RT}_v(d)]$. Then the Fisher information of any finite set of structural observations is zero for almost every $\theta\in\Theta$.*

*Proof.* The map $\theta\mapsto \mathrm{RT}(d)$ is piecewise constant: it changes only when the argument of the minimum in (2) crosses a tie, i.e. on a set of $\theta$ of Lebesgue measure zero. On each open cell of the resulting partition the likelihood is constant, hence its gradient vanishes and so does the Fisher information, the covariance of the score. $\square$

Proposition 1 formalises an intuition practitioners meet constantly: perturbing a weight by one percent changes nothing, so a local sensitivity analysis reports the weight unidentifiable even when a global change would reroute half the network. Identifiability results for routing metrics must therefore either restrict attention to the linear additive case and exploit the polyhedral structure of the feasible weight set [6], or introduce a regularised observation model. We take the second route, because the first cannot represent the composite and power-law families of Table I. Fisher-information experiment design for tomography [26], [27] shares the design logic, but there the observation model is already differentiable in the parameters; here the model must be regularised before it has a derivative, and the derivative that results is that of a decision rule.

## B. The routing Fisher information

Under the Gibbs model (4)–(5) the structural likelihood is differentiable in $\theta$, and its Fisher information at a single observation $(v,d)$ can be written explicitly. The key step is the sensitivity of a candidate path.

**Lemma 1 (path sensitivity).** *Let $\pi^\star(n,d)$ be a shortest path from $n$ to $d$ under $m$. Then, wherever the shortest path is unique,*

$$ \frac{\partial}{\partial\theta}\Big[m_{(v,n)}+D_\theta(n,d)\Big]=\nabla_\theta m_{(v,n)}+\sum_{e\in\pi^\star(n,d)}\nabla_\theta m_e . $$

*Proof.* The shortest-path distance is the minimum of finitely many linear-in-$m$ functions, $D_\theta(n,d)=\min_\pi\sum_{e\in\pi}m_e$. By the envelope theorem (Danskin), the gradient of the minimum equals the gradient of the active branch, i.e. of the unique minimising path. $\square$

*Remark 1 (ECMP and ties).* When several shortest paths tie, $D_\theta$ is not classically differentiable; by Danskin's theorem its Clarke subdifferential is the convex hull of the gradients of the active branches, and the directional derivative is the minimum of $\langle\nabla D_{\text{branch}},\delta\theta\rangle$ over the active branches. Lemma 1 is then read with a subgradient selected by the perturbing direction, and the tied alternatives enter the information through the mixture weights $p_n$. The Gibbs model smooths the *selection* layer but not the distance layer, whose kinks persist inside $c_n$. Generically ties occur on a set of parameters of measure zero, so Proposition 1 is unaffected; for ECMP, where ties persist over an open set, the information is evaluated from the subgradients of the active branches.

Lemma 1 makes the analysis computable: one all-pairs shortest-path computation yields, for every ordered pair, both the distance and its gradient, by accumulating per-link Jacobians along the shortest-path tree, at cost $O(n(m\log n+n\bar\ell(d-1)))$ — a constant factor over Dijkstra.

**Proposition 2 (structural information).** *With $c_n$ and $\tilde p_n$ as in (4)–(5), let $g_n=\partial c_n/\partial\theta$ and $\bar g=\sum_n p_n g_n$. The Fisher information of the observation $(v,d)$ is*

$$ J_{v,d}=\frac{(1-\varepsilon)^2}{\tau^2}\sum_{n\in N(v)}\frac{p_n^{2}}{\tilde p_n}\,(g_n-\bar g)(g_n-\bar g)^{\top}. $$

*Proof.* For a categorical model the Fisher information is $\sum_n \tilde p_n^{-1}(\partial_\theta \tilde p_n)(\partial_\theta \tilde p_n)^\top$. From (4)–(5), $\partial_\theta\tilde p_n = -(1-\varepsilon)\tau^{-1}p_n(g_n-\bar g)$, and substituting gives (7). $\square$

Two facts follow. First, $J_{v,d}\succeq 0$, so information is additive and never destructive. Second, $J_{v,d}=0$ if and only if all candidate paths have identical sensitivity, $g_n=\bar g$ for every neighbour $n$ — a router whose choice is insensitive to the parameter, for instance a degree-two router whose two candidate paths share the same downstream path. This identifies *uninformative observations* without experiment, and is the mechanism behind the modality ablations of Section VII-E.

The physical and semantic channels contribute

$$ J^{\mathrm{P}}_{e}=\frac{1}{\sigma^2}\,\nabla_\theta m_e \nabla_\theta m_e^{\top}, $$

$$ J^{\mathrm{M}}_{e}=\frac{(\partial_\theta p_e)(\partial_\theta p_e)^{\top}}{p_e(1-p_e)}, $$

with $p_e$ the event probability in (6). Equation (9) makes explicit when semantic events are useful: the denominator $p_e(1-p_e)$ is largest at $p_e=\tfrac12$, i.e. for links whose metric sits near the threshold, and the numerator vanishes as the logistic saturates.

## C. Cramér–Rao bound, information gain and identifiability

Let $J_0$ be the precision of a Gaussian prior on $\theta$, and let $\mathcal{S}$ be a set of observations with information matrices $\{A_i\}_{i\in\mathcal{S}}$. The posterior precision is $J(\mathcal{S})=J_0+\sum_{i\in\mathcal{S}}A_i$, and for any unbiased estimator

$$ \mathbb{E}\big[(\hat\theta-\theta)(\hat\theta-\theta)^\top\big]\succeq J(\mathcal{S})^{-1}. $$

The bound is the right currency for observability: it says how precisely the protocol *can* be recovered, independently of the algorithm, and thereby separates "the data are insufficient" from "the algorithm is weak". Section VII-B tests how tight (10) is.

The differential entropy of the Gaussian posterior is $\tfrac12\log\det(2\pi e J(\mathcal{S})^{-1})$, so the reduction attributable to $\mathcal{S}$ is

$$ \Delta(\mathcal{S})=\tfrac12\log\det\!\big(J_0+\textstyle\sum_{i\in\mathcal{S}}A_i\big)-\tfrac12\log\det J_0 , $$

measured in nats and equal to the mutual information between $\theta$ and the observations under the linear-Gaussian approximation. We use $\Delta$ as the scalar figure of merit; it is monotone in the Loewner order, so a set that dominates another in information always scores higher.

Finally, (10) delivers a cheap and exact local identifiability test: $\theta$ is identifiable from $\mathcal{S}$ if and only if $J(\mathcal{S})$ is positive definite. A null eigenvector of a singular $J(\mathcal{S})$ names the unidentifiable combination — a diagnosis far more informative than a failed optimisation.

## D. Distinguishing protocol families

Parameter observability is not structural observability. An operator may not need the exact weights; it may need to know whether the protocol is additive or composite. For two candidate families with parameters $\theta_A,\theta_B$, the expected log-likelihood ratio accumulated over $\mathcal{S}$ is the sum of per-observation Kullback–Leibler divergences,

$$ \mathcal{D}(\mathcal{S})=\sum_{i\in\mathcal{S}}\mathrm{KL}\big(p(\cdot\mid\theta_A)\,\|\,p(\cdot\mid\theta_B)\big), $$

by conditional independence. A set optimal for $\Delta$ need not be optimal for $\mathcal{D}$: estimation rewards observations with large *gradients*, discrimination rewards observations with large *separations*. Section VII-F shows that the same design machinery serves both objectives by substituting the per-observation matrix, and reports that the two optima differ systematically. The scope of (12) should be stated plainly: it is a *discrimination* criterion for two families whose parameter values are known, not a model-selection procedure for unknown parameters. Replacing each family by its marginal likelihood over $\theta$ — a composite hypothesis test — would be the natural next step and is not attempted here.

# V. Observation-Set Design

## A. Problem statement

Let $\mathcal{C}$ be the catalogue of admissible observations, each with information matrix $A_i\succeq 0$ and cost $c_i>0$ (a router query, a telemetry subscription, a log pull). Given a budget $B$, choose $\mathcal{S}\subseteq\mathcal{C}$ to maximise $\Delta(\mathcal{S})$:

$$ \max_{\mathcal{S}\subseteq\mathcal{C}}\ \log\det\Big(J_0+\sum_{i\in\mathcal{S}}A_i\Big)\quad \text{s.t.}\quad \sum_{i\in\mathcal{S}}c_i\le B. $$

Problem (13) is a cardinality- or knapsack-constrained D-optimal design, NP-hard in general, with structure we now exploit.

Three remarks fix its meaning. First, the design is *local*: each $A_i$ is evaluated at a nominal parameter $\theta_0$ while the parameters to be estimated are unknown. In the controlled experiments $\theta_0$ is the generating parameter of the instance — the local-design convention, measuring the information attainable at the truth — with channel constants calibrated at the nominal instance of Section III-D; in deployment $\theta_0$ would come from a prior instance or a first-pass estimate, and the robust variant of Section V-C covers $\theta_0\neq\theta$. Second, the costs $c_i$ are abstract: they may encode query time, bandwidth, licence fees or operational risk, and need not be equal. Third, the catalogue contains every admissible observation, including those with $A_i=0$; a zero-information observation has zero marginal gain, is never selected, and does not affect the guarantee of Theorem 1, though it is counted in $|\mathcal{C}|$. No candidate in the ten-topology pool attains $A_i=0$ exactly — even a degree-two router's two candidates have distinct sensitivity vectors because their first links differ — but the semantic channel contains candidates with numerically negligible information (matrix norm down to $5\times10^{-6}$), so the criterion prunes nothing and $|\mathcal{C}|$ is the number of admissible candidates.

## B. Submodularity and the greedy guarantee

**Theorem 1.** *The set function $F(\mathcal{S})=\log\det(J_0+\sum_{i\in\mathcal{S}}A_i)$ is monotone and submodular on $2^{\mathcal{C}}$ whenever $J_0\succ 0$ and $A_i\succeq 0$.*

*Proof.* Monotonicity: $J_0+\sum_{i\in\mathcal{S}}A_i \preceq J_0+\sum_{i\in\mathcal{S}'}A_i$ in the Loewner order for $\mathcal{S}\subseteq\mathcal{S}'$, and $\log\det$ is nondecreasing on the cone of positive-definite matrices. Submodularity: for $\mathcal{S}\subseteq\mathcal{S}'$ and $j\notin\mathcal{S}'$, the marginal gain is $\log\det(I+(J_0+\sum_{i\in\mathcal{S}}A_i)^{-1/2}A_j(J_0+\sum_{i\in\mathcal{S}}A_i)^{-1/2})$, whose argument is Loewner-dominated when $\mathcal{S}$ is replaced by $\mathcal{S}'$; since $\log\det(I+\cdot)$ is concave and nondecreasing on the PSD cone, the marginal gain cannot increase. $\square$

Theorem 1 is the routing-specific instantiation of a general result [9], [21]; its content here is that the per-observation information matrices of Section IV are positive semidefinite and additive, which conditional independence guarantees. Two corollaries follow.

**Corollary 1 (cardinality budget).** *Greedy selection, which at each step adds the observation of largest marginal gain, returns a set $\hat{\mathcal{S}}$ with $F(\hat{\mathcal{S}})\ge(1-1/e)\,F(\mathcal{S}^\star)$ [20].*

**Corollary 2 (cost budget).** *With per-item costs, the density rule that maximises marginal gain per unit cost returns a set whose gain is at least $\tfrac12(1-1/e)$ of the optimum, and the bound is tight for the fractional relaxation [22].* Recent analyses sharpen the modified greedy for knapsack constraints [23]; the constant is not the point here — the point is that the density rule stays within a constant factor of the best integral plan, and Section VII-D measures how close it gets to the concave relaxation in practice.

Both corollaries require only oracle access to $F$, i.e. to $\log\det$ of a $(d-1)\times(d-1)$ matrix; since $d\le 5$ in all our families, a marginal evaluation costs a few dozen floating-point operations, and the dominant cost is catalogue construction — the all-pairs computation of Lemma 1, once per protocol instance. Lazy evaluation [28] exploits diminishing returns to avoid recomputing marginal gains that cannot have increased; it preserves Corollary 1 while reducing the number of $\log\det$ evaluations by an order of magnitude on catalogues of $10^3$–$10^4$ items.

## C. Robust and multi-objective variants

Two refinements are used in the experiments. *Robust design:* if $\theta$ is only known to lie in an ambiguity set $\Theta_0$, the design maximises the worst-case gain, $\max_{\mathcal{S}}\min_{\theta\in\Theta_0}\Delta(\mathcal{S};\theta)$, which the saturating greedy of Krause *et al.* [21] handles with a constant-factor guarantee for finite $\Theta_0$. *Discrimination-aware design:* replacing $A_i$ by the per-observation KL divergence of (12) yields a design that maximises structural discriminability with the same greedy. Submodularity, however, is now only local: for close parameter values the KL divergence is approximated to second order by a Fisher quadratic form, each per-observation contribution is a positive semidefinite quadratic form, and the argument of Theorem 1 carries over; when the families differ substantially, the per-observation KL is no longer a quadratic form and the $(1-1/e)$ guarantee degrades to a heuristic — Section VII-F shows exactly this.

## D. Complexity

Catalogue construction costs $O(n(m\log n+n\bar\ell(d-1)))$ plus $O(|\mathcal{C}|\,d^{2})$ for the per-observation matrices. Greedy selection costs $O(|\mathcal{C}|\,B\,d^{3})$ in the worst case and $O(|\mathcal{C}|\,d^{3}+B\log|\mathcal{C}|\,d^{3})$ with lazy evaluation. For the largest topology in our suite ($|V|=754$, $|E|=895$, $|\mathcal{C}|=2477$) the entire pipeline runs in 0.65 s on a single core (Section VII-H).

# VI. Estimation under Noisy and Contaminated Observations

The design of Section V tells the operator what to collect; this section says what to do with it. The Cramér–Rao analysis is only meaningful if an estimator attains it, and the estimator must survive the gross errors real logs contain.

## A. Maximum likelihood with analytic gradients

Given observations $\{(i,y_i)\}_{i\in\mathcal{S}}$, the negative log-likelihood is

$$ \mathcal{L}(\theta)=-\sum_{i\in\mathcal{S}}\log p_i(y_i\mid\theta), $$

with the three channel likelihoods implied by (4)–(6). Because every channel is parameterised in closed form, the gradient is analytic. For a structural observation at $(v,d)$ reporting neighbour $a$,

$$ \frac{\partial \mathcal{L}}{\partial\theta}=-\frac{(\partial_\theta \tilde p_a)}{\tilde p_a}=\frac{1-\varepsilon}{\tau}\,\frac{p_a}{\tilde p_a}\,(g_a-\bar g), $$

and the physical and semantic terms follow by differentiating (7)–(9). Analytic gradients remove the finite-difference noise that would contaminate a comparison against a bound, and make each likelihood evaluation cost one all-pairs shortest-path computation, so a fit on a 160-observation problem with three restarts completes in 0.4 s on a single core. The likelihood is smooth but not convex, because changing $\theta$ can change which path is shortest; we use L-BFGS-B [29] with box constraints from multiple starting points and retain the best terminal objective, three restarts sufficing in all reported experiments. Even so the finite-sample error distribution remains heavy-tailed (Section VII-B).

## B. Consistency checking of a partial routing tree

A mis-reported next hop is not merely noise; it is often *inconsistent*. Following reported next hops towards a destination must terminate at that destination, because a correct routing table is a tree per destination; a wrong entry either creates a cycle or diverts the walk into a router whose own reported next hop contradicts the first. This yields a parameter-free detector that needs no knowledge of $\theta$ and runs before estimation. It is precise but incomplete — an error that happens to point along a consistent path is invisible — and is therefore combined with the likelihood-based filter of Section VI-C.

## C. Contamination-aware estimation

A mis-reported next hop is not Gaussian noise; it is an outcome generated by the wrong mechanism. The observation model should therefore be the contamination mixture already written in (5), with the uniform floor interpreted as the error component and $\varepsilon$ treated as an unknown *contamination rate* $\rho$. Contamination models of this form, and the associated breakdown-point analysis, are the classical framework of robust statistics [30]. Writing $q_n=1/|N(v)|$, the mixture likelihood is

$$ p_\rho(y\mid\theta)=(1-\rho)\,p_\theta(y)+\rho\,q_y , $$

whose stationarity conditions are solved by alternating expectation and maximisation. The expectation step computes the posterior probability that a report is genuine,

$$ w_j=\frac{(1-\rho)\,p_\theta(y_j)}{(1-\rho)\,p_\theta(y_j)+\rho\,q_{y_j}} , $$

the maximisation step re-estimates $\theta$ by weighted maximum likelihood, and the rate follows from the same weights,

$$ \hat\rho=1-\frac{1}{|\mathcal{S}_\mathrm{S}|}\sum_{j\in\mathcal{S}_\mathrm{S}}w_j , $$

where $\mathcal{S}_\mathrm{S}$ is the set of structural observations. Equations (16)–(18) are an iteratively reweighted maximum-likelihood scheme whose weights carry a probabilistic meaning — the posterior probability that a datum is genuine — instead of a heuristic Huber penalty, and are bounded away from zero for genuine but improbable outcomes. That distinction matters empirically: hard trimming discards exactly the tail observations that constrain the model, whereas the mixture weights retain them with a small weight. The estimated rate $\hat\rho$ is an operational diagnostic in its own right, measuring how stale the reported routing state is; and the scheme reduces to ordinary maximum likelihood as $\hat\rho\to0$.

It is worth stating in advance the regime in which (16)–(18) pays. The benefit of the mixture estimator decreases as the ratio of observations to parameters grows; when $J(\mathcal{S})$ is already strongly over-determined, as at the sizes the design recommends, the cost of down-weighting to remove bias can exceed its benefit, and the plain maximum-likelihood estimator is already sufficient. In that regime the main deliverable of the contamination-aware mechanism is the diagnostic $\hat\rho$, and Section VII-G confirms both halves of this prediction.

# VII. Experiments

## A. Data, protocol instances and baselines

**Topologies.** All experiments use real ISP topologies from the Internet Topology Zoo [7], read from the published GraphML files. The Zoo is a standard benchmark for topology-driven network research; using it evaluates the design on real backbone structures rather than synthetic graphs, and the collection year of the topologies does not affect a framework that applies to any given graph. The pool is defined by a deterministic size rule rather than by sampling: every network in the collection with $10\le|V|\le 53$, which yields exactly ten topologies (Cesnet1993, Ibm, Internetmci, AttMpls, BtNorthAmerica, Geant2012, Cernet, LambdaNet, Iris, BeyondTheNetwork). The design experiments (E2, E3, E6, E8) use all ten; the experiments that refit the estimator use fixed subsets — six topologies for E1, eight for E4 and E7 (all but LambdaNet and Iris), listed in the released scripts — held identical across configurations so every comparison is paired; the subsets are a run-time budget, not a sampling decision. The scalability experiment (E5) uses all eighteen topologies with $|V|\le 754$, the largest being Kdl ($|V|=754$, $|E|=895$).

**Link features.** The Zoo supplies connectivity and geography but not link metrics, so the four features of Table I are synthesised following the convention of the topology-based tomography literature: propagation delay is $1.5$ times the great-circle distance between endpoints divided by $2\times10^{5}\,\mathrm{km/s}$, plus a gamma queueing term; loss is Beta$(1.2,60)$ plus a length-dependent term clipped to $[0,0.05]$; utilisation is Beta-distributed around a regime mean of $0.45$; SNR is $\mathcal{N}(0.72,0.12^{2})$ clipped to $(0,1]$. Every column is divided by its maximum. All draws use a per-topology seed, so features are fixed across experiments and regenerable exactly.

**Protocol instances.** For each (topology, family) pair $\theta$ is drawn uniformly from $[0.25,1.75]^{d}$ with the anchor pinned to one, keeping the induced metric within a factor of seven of nominal — the range in which a real operator's weights plausibly lie. Channel constants are calibrated once per instance from the nominal protocol (Section III-D) and frozen: $\tau=0.30\,\overline{m}$, $\sigma=0.60\,\mathrm{sd}(m)$, $\kappa=\mathrm{median}(m)$, $s=\mathrm{sd}(m)$, $\delta=0.05$, $\varepsilon=0.05$. Instrumentation is limited to a fixed random 25% of links (physical) and 40% of routers (semantic), which makes the design problem non-trivial: on the ten topologies the physical catalogue has 2–19 entries (mean 13) against 250–700 structural entries, so the high-resolution modality saturates after a dozen observations. Fisher matrices used for design are evaluated at the generating parameter (Section V-A).

**Baselines.** Seven reference designs run on the *same* catalogue and budget: (i) *degree* and (ii) *betweenness* rank nodes or links by static centrality and take the top-$B$; (iii) *stratified* samples uniformly across degree strata; (iv) *random* is the unbiased control; (v) *A-optimal greedy* minimises $\mathrm{tr}\,J(\mathcal{S})^{-1}$ [8]; (vi) *stochastic greedy* is the randomised variant of Mirzasoleiman *et al.* [28]; and (vii) *greedy + swap* adds a two-pass local search to our greedy, which makes it a near-optimal upper benchmark rather than a competitor. The cost-aware experiment adds a unit-cost cardinality greedy, its budget-feasible truncation, and the concave relaxation bound. Every reported number is a mean or median over the topology set, and every stochastic quantity uses fixed seeds: E1 uses 20 repetitions per cell, E4 ten, E7 twenty with common random numbers across rates, and E8 is deterministic. The suite runs in under an hour on one desktop core; code, seeds and commands are released.

## B. Is the bound attainable?

Figure 1 reports the Cramér–Rao analysis of E1 — the data-only bound against the empirical variance, and the efficiency ratio, against the budget — as medians over the six topologies.

![Fig. 1. Cramér–Rao analysis (E1). (a) Empirical variance of the maximum-likelihood estimator against the data-only bound, for the structural-only and the multimodal catalogue. (b) Efficiency ratio; the structural-only design stays above the bound at every budget, while the multimodal design sits on it.](figures/fig_crlb.png){width=6.6in}

Three findings emerge. *First, the structural channel alone does not attain the bound, and cannot.* Across budgets and families its efficiency ratio ranges from 1.6 to 24 (median 3.2 for additive, 2.0 for log-affine), and the gap does not close as the budget grows: at $B=160$, with roughly 60 routers probed towards 15 destinations, the RMSE is still 0.9–1.0 against a predicted 0.37–0.47. The reason is the geometry of the channel, not a weak optimiser: a routing table constrains the parameters only through ranking inequalities, so the likelihood is piecewise smooth with many near-equivalent maxima, and the reports are far from independent once they share a destination. The bound describes local curvature at the truth; the estimator lives in a landscape where that curvature is repeatedly interrupted.

*Second, adding one continuous channel is enough.* With physical and semantic observations in the catalogue the ratio drops to 0.8–4.9 (median 1.8 additive, 1.2 log-affine), and the RMSE tracks the predicted standard deviation within a factor of two in all eight multimodal cells — and in none of the eight structural-only cells. At $B=20$ the multimodal design is already at the bound, while the structural design needs an order of magnitude more observations and still misses it: resolution, not volume, is the binding constraint.

*Third, the residual error at large budgets is bias, not variance.* At $B=160$ the ratio rises again for the additive family (4.9) although the variance is below the bound; the median bias shows why. The finite-sample error distribution is heavy-tailed: in a minority of repetitions the likelihood admits several near-equivalent optima, and the multi-start strategy returns the one with the highest likelihood, which need not be the closest to the truth. The bound predicts *efficiency* but not *reliability*; the dominant failure mode is a small number of large errors, not a broad spread.

## C. Observation-set design

Table II and Figure 2 compare the eight designs on all ten topologies and four families at budgets from 5 to 60. Entries are the achieved information gain divided by the gain of our greedy on the same instance, so 1.000 is the reference and the local-search variant can slightly exceed it.

**TABLE II. Observation-set design (E2).** Ratio of the achieved $\Delta\log\det J$ to that of the submodular greedy, mean over ten topologies and four families; the last column is the mean absolute gain in nats.

| Method | $B$=5 | 10 | 20 | 40 | 60 | mean | gain (nats) |
|---|---|---|---|---|---|---|---|
| Ours (submodular) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 12.34 |
| Greedy + swap | 1.001 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 12.35 |
| Stochastic greedy | 0.913 | 0.966 | 0.993 | 0.999 | 1.000 | 0.974 | 12.06 |
| A-optimal greedy | 0.960 | 0.972 | 0.975 | 0.980 | 0.985 | 0.974 | 12.05 |
| Random | 0.230 | 0.343 | 0.471 | 0.597 | 0.676 | 0.463 | 5.69 |
| Degree | 0.209 | 0.267 | 0.380 | 0.444 | 0.497 | 0.359 | 4.30 |
| Betweenness | 0.201 | 0.251 | 0.377 | 0.443 | 0.497 | 0.354 | 4.23 |
| Stratified | 0.174 | 0.220 | 0.298 | 0.382 | 0.430 | 0.301 | 3.83 |

![Fig. 2. Observation-set design (E2). (a) Achieved D-optimality relative to the submodular greedy, as a function of the budget. (b) Modality composition of the selected set: the design buys high-resolution telemetry first and structural coverage afterwards.](figures/fig_selection.png){width=6.6in}

The submodular greedy is never beaten: it matches or exceeds every competitor at every budget, and the local-search refinement changes the objective by less than $0.02\%$ — the empirical counterpart of Corollary 1, the greedy being already within the guarantee. The two other algorithms that target $\log\det$ (stochastic and A-optimal greedy) come within $2.6\%$ and $2.5\%$, the gap concentrated at small budgets where the first few observations matter most.

The gap to the *topology-driven* heuristics is what makes the design worth doing. Degree, betweenness and stratified sampling reach only 17–21% of the achievable gain at $B=5$ and 43–50% at $B=60$; averaged over budgets they deliver 30–36% of the greedy's gain from the same catalogue — a factor of three in information for the same effort. The gap is systematic: centrality proxies *where traffic is*, whereas the objective asks *where the parameters are constrained*. Random selection, which at least covers the catalogue uniformly, is substantially better than all three heuristics (46% on average): a principled heuristic with the wrong target is worse than no heuristic at all.

The composition panel explains the mechanism. At $B=5$ the selected set contains $4.5$ physical and $0.2$ structural observations on average — the design spends its whole budget on telemetry, and the five physical measurements deliver 10.6 nats, more than the structural catalogue reaches at any budget in our sweep, where it plateaus near 8 nats. As the budget grows the physical catalogue is exhausted (mean 13 entries) and the design switches to structural coverage: at $B=60$ the set is 39 structural, 12 physical and 5 semantic observations. The transition is automatic and depends on the instrumentation density of the network — exactly the behaviour a human designer would want but would find hard to specify in advance.

## D. Cost-aware design

Corollary 2 assumes observations have different costs; Section VII-C used a cardinality budget, the special case of equal costs. We now make costs explicit: a physical telemetry subscription is ten times as expensive as a structural query and a semantic log pull twice as expensive, $c_{\mathrm{phys}}:c_{\mathrm{struct}}:c_{\mathrm{sem}}=10:1:2$ — a subscription needs an agent or a mirror port, a router query is a scripted read, a log pull is cheap but not free. The ratios are illustrative, so the experiment is repeated at $20:1:2$.

Three designs are compared on the same catalogue, topologies and families at cost budgets $W\in\{40,80,160\}$: (i) the density greedy of Corollary 2, adding at each step the observation of largest marginal gain per unit cost that still fits $W$; (ii) the cardinality greedy of Section VII-C, run with an item budget equal to $W$ and otherwise ignoring costs; and (iii) the same greedy ordering truncated to the items that fit $W$. We also compute the concave relaxation $\max\{\log\det(J_0+\sum_i x_i A_i):0\le x_i\le1,\ \sum_i c_i x_i\le W\}$, which contains every integral plan and therefore upper-bounds the achievable gain, by projected gradient ascent. Table III and Figure 3 report the results.

**TABLE III. Cost-aware design (E8).** Means over ten topologies and four families; costs are $10:1:2$ (physical:structural:semantic). The last column is the gain as a percentage of the concave relaxation bound; the cardinality greedy exceeds 100% because it violates the cost budget (its actual cost is shown in the cost column).

| $W$ | Design | $\lvert\mathcal{S}\rvert$ | cost | gain (nats) | gain/cost | % of bound |
|---|---|---|---|---|---|---|
| 40 | Density (ours) | 20.0 | 40.0 | 10.764 | 0.269 | 98.1 |
| 40 | Cardinality, truncated | 6.5 | 40.0 | 10.403 | 0.260 | 95.0 |
| 40 | Cardinality, ignoring cost | 38.7 | 150.2 | 13.171 | 0.094 | 119.0 |
| 80 | Density (ours) | 32.9 | 77.2 | 12.230 | 0.157 | 99.7 |
| 80 | Cardinality, truncated | 14.3 | 77.2 | 11.918 | 0.153 | 97.3 |
| 80 | Cardinality, ignoring cost | 74.7 | 193.1 | 13.600 | 0.076 | 110.2 |
| 160 | Density (ours) | 67.6 | 149.2 | 13.316 | 0.092 | 99.9 |
| 160 | Cardinality, truncated | 41.5 | 149.2 | 13.091 | 0.090 | 98.3 |
| 160 | Cardinality, ignoring cost | 146.7 | 276.0 | 13.924 | 0.057 | 104.2 |

![Fig. 3. Cost-aware design (E8). (a) Information gain per unit cost for the density rule, the truncated cardinality greedy and the cardinality greedy that ignores costs (hatched; it exceeds the budget). (b) Gain as a percentage of the concave relaxation bound for the two budget-feasible designs; the dotted line is 100%.](figures/fig_cost.png){width=6.8in}

Three findings follow. *First, the density rule is close to the relaxation bound*: 98.1%, 99.7% and 99.9% at $W=40,80,160$, against 95.0%, 97.3% and 98.3% for the truncated cardinality greedy. Both are far above the 31.6% worst-case factor of Corollary 2, so the guarantee is loose here while the empirical behaviour is nearly optimal; the gap between the two feasible rules is small but consistent (3.1, 2.4 and 1.6 points), because the truncated greedy commits to the highest-gain item even when a cheaper combination has a larger gain per unit cost.

*Second, ignoring costs is expensive.* The cardinality greedy with the same item budget spends 3.8, 2.4 and 1.7 times the budget at $W=40,80,160$ (cost 150.2 against 40). It buys more information — 13.171 against 10.764 nats at $W=40$, a 22% gain — but at 3.8 times the cost, so its information per unit cost is 2.9 times lower at $W=40$ (0.094 against 0.269), 2.1 times lower at $W=80$ and 1.6 times lower at $W=160$.

*Third, the optimal mix shifts with cost.* At $W=40$ the density rule buys 2.0 physical, 1.8 semantic and 16.1 structural observations on average, whereas the cardinality greedy buys 12.1, 2.8 and 23.9. Once the first telemetry subscriptions have saturated the three-dimensional parameter space, the density rule trades expensive telemetry for structural coverage — the saturation effect of Section VII-C, now expressed in cost. At $20:1:2$ the density rule still reaches 93.5%, 98.2% and 99.7% of the bound (truncated greedy 83.8%, 92.3%, 96.0%), so its advantage widens with cost heterogeneity.

## E. Which modality carries what

Figure 4 reports the modality ablation: the same greedy design applied to seven modality subsets at four budgets.

![Fig. 4. Modality ablation (E3). Information gain against budget for seven modality subsets, mean $\pm$ s.d. over topologies and families. The curves saturate because $\theta$ is only three-dimensional; what distinguishes the subsets is how fast they reach the plateau.](figures/fig_modality.png){width=3.5in}

*Per-observation value is ordered $P\gg M>S$; total value is ordered $S>M$.* A single physical observation carries about 2.1 nats at $B=5$, so twelve saturate the three-dimensional parameter space; the structural channel needs forty observations for 7.6 nats, because each next-hop report aggregates an entire path and constrains only the *ranking* of candidates; the semantic channel is weakest per observation (0.9 nats) but second most abundant. The ordering reverses once coverage counts: with 391 structural candidates against 12 physical ones, structural observation remains the only modality that can be scaled.

*Semantic events substitute for telemetry rather than complement it.* The marginal value of the semantic channel is 1.3 nats when added to the structural catalogue ($S+M$ versus $S$ at $B=40$) but essentially zero when telemetry is already present (13.0 versus 12.9 nats). Log events carry the same coarse threshold-level information that telemetry carries at high resolution; once the resolution is paid for, the logs are redundant. For an operator who cannot instrument links — the common case in the networks this paper targets — the semantic channel is nonetheless the cheapest way to more than double the information obtainable from structural reports alone.

## F. Estimation-optimal versus discrimination-optimal design

Section IV-D argued that a plan optimal for estimating $\theta$ need not be optimal for deciding *which* protocol is deployed. Table IV tests the claim: for each family pair we build two plans on the same catalogue at $B=40$, one maximising $\Delta$ (denoted $D$) and one maximising the summed KL divergence of (12) (denoted $K$), and evaluate both in both currencies.

**TABLE IV. Estimation-optimal versus discrimination-optimal design (E6).** Means over ten topologies; overlap is the fraction of observations the two plans share.

| Family pair | overlap | $\mathrm{KL}_{D}/\mathrm{KL}_{K}$ | $\Delta_{K}/\Delta_{D}$ | $\Delta_{D}$ (nats) | $\mathrm{KL}_{K}$ (nats) |
|---|---|---|---|---|---|
| additive vs. composite | 0.68 | 1.000 | 0.973 | 13.69 | 38804 |
| additive vs. log-affine | 0.57 | 0.880 | 0.945 | 13.69 | 52.5 |
| additive vs. power-law | 0.57 | 0.872 | 0.936 | 13.69 | 48.1 |
| composite vs. power-law | 0.55 | 0.951 | 0.943 | 11.55 | 1132 |

The two optima are genuinely different: the plans share only 55–68% of their observations, so a third to a half of the effort is allocated differently depending on the question asked. The cost of asking the wrong question is asymmetric: a plan built for estimation recovers only 87–100% of the achievable discrimination — the penalty is largest for the pairs whose metrics are most similar (additive versus power-law, 87%), which are also the hardest to tell apart; a plan built for discrimination recovers 94–97% of the achievable information for estimation in every pair. When only one plan can be afforded, the discrimination-optimal plan is therefore the better single choice. The asymmetry is geometric: separating two models rewards observations with large *responses*, and large responses tend to come with large gradients.

## G. Gross reporting errors and structural redundancy

The next experiment asks what happens when a fraction $\rho$ of reported next hops is simply wrong. The injected corruption is the one a stale routing information base produces: the report names the *least* preferred neighbour — the backup path a policy would take if the metric had drifted — rather than a uniformly random one. The generating law is set to pure Gibbs ($\varepsilon=0$ in (5)): with a uniform floor present, a genuine outcome and a gross error both carry probability at least $\varepsilon/|N(v)|$, so contamination is unidentifiable from a single datum and no estimator or detector could separate them.

Table V and Figure 5 report, over eight topologies at $B=60$ (about 39 structural, 12 physical and 5 semantic observations) and ten repetitions, the median absolute bias, the median MSE, the detection precision, recall and $F_1$ of the residual rule, and the estimated contamination rate $\hat\rho$.

**TABLE V. Gross reporting errors (E4).** Medians over eight topologies and ten repetitions; $\rho$ is the true contamination rate and $\hat\rho$ its estimate. Bias and MSE are per free parameter.

| $\rho$ | bias (MLE) | bias (mixture) | MSE (MLE) | MSE (mixture) | prec. | rec. | $F_1$ | $\hat\rho$ |
|---|---|---|---|---|---|---|---|---|
| 0.000 | 0.182 | 0.187 | 0.059 | 0.062 | 0.800 | 0.800 | 0.800 | 0.026 |
| 0.050 | 0.182 | 0.182 | 0.061 | 0.057 | 0.775 | 0.738 | 0.738 | 0.088 |
| 0.100 | 0.211 | 0.243 | 0.090 | 0.091 | 0.909 | 0.651 | 0.720 | 0.226 |
| 0.200 | 0.212 | 0.207 | 0.078 | 0.075 | 0.940 | 0.692 | 0.785 | 0.359 |
| 0.300 | 0.285 | 0.261 | 0.124 | 0.122 | 0.991 | 0.637 | 0.752 | 0.438 |

![Fig. 5. Robustness to gross reporting errors (E4). (a) Median absolute bias of the plain maximum-likelihood estimator and of the contamination-aware mixture estimator. (b) Median MSE. (c) Detection $F_1$ and the estimated contamination rate $\hat\rho$ against the true rate; the dotted line is $\hat\rho=\rho$.](figures/fig_robust.png){width=7.2in}

Three results from this experiment, one of them negative, are worth reporting. *Gross errors hurt, but far less than the constant-$d$ intuition suggests.* Raising contamination from zero to 30% increases the median bias by 57% (0.182 to 0.285) and the median MSE by a factor of 2.1 (0.059 to 0.124). The growth is markedly sub-linear: the first 10% costs almost nothing, and damage appears only once corrupted entries are numerous enough to outvote genuine ones in a direction. The mechanism is the observation ratio: with three free parameters and $|\mathcal{S}_\mathrm{S}|\approx39$ structural observations, each parameter is over-determined by a factor of thirteen, so a few contradictory reports are absorbed by the fit. To separate the contribution of the design from that of the estimator, a companion run (same design, independent parameter draws, ten repetitions) repeated the $\rho=0.2$ experiment with a degree-ranked plan of the same size: the D-optimal plan's median MSE rises from 0.0419 to 0.0589 (+41%), whereas the degree-ranked plan sits at 0.4024 without contamination and 0.4976 with it — an order of magnitude worse even before a single error is injected. The design changes the *level* of the error, not the relative slope.

*The contamination-aware estimator does not improve on the plain one at this volume.* Its bias is 8% lower at $\rho=0.3$ (0.261 against 0.285) and its MSE is indistinguishable; at $\rho=0.1$ it is worse (0.243 against 0.211). The two failure modes trade off as the theory says: down-weighting corrupted data removes bias but also information, and with an over-determination factor of thirteen the bias removed is already smaller than the variance added. The machinery of Section VI-C is thus a small-sample tool, useful when the budget is comparable to the parameter count — the regime Section V is built to avoid; what the mixture model delivers unconditionally is the diagnostic $\hat\rho$.

*The contamination rate is recoverable, the individual datum is not.* The estimate $\hat\rho$ tracks the true rate across the whole range (0.026, 0.088, 0.226, 0.359, 0.438 against 0, 0.05, 0.1, 0.2, 0.3), with a roughly constant offset of $0.13$ and the correct slope. The offset is structural: a genuine draw that selects an improbable neighbour is indistinguishable, from a single observation, from a corrupted one, so the mixture attributes part of the genuine tail to contamination. Detection precision rises with $\rho$ (0.80 to 0.99) while recall falls (0.80 to 0.64). Operationally, $\hat\rho$ is a *trend* indicator of how stale the reported routing state is, not an absolute error budget. The parameter-free consistency check of Section VI-B is almost never triggered here, because the D-optimal objective spreads structural observations across destinations (each destination is covered at only 2.6 routers on average), so a next-hop walk terminates before a cycle closes; tree-consistency checking needs *depth* per destination, a complementary design objective.

*Does redundancy buy robustness?* The comparison above is between a D-optimal and a degree-ranked plan, which differ in composition, conditioning, anchoring and the number of structural observations at once. To isolate structural redundancy we hold everything else fixed. On the eight instances of E4 (same seeds, catalogues and parameter draws) both plans share the same continuous anchor — the physical and semantic observations selected by the multimodal D-optimal plan at $B=60$ — and differ only in the structural block, a prefix of one and the same structural-only D-optimal ordering truncated at 12 or 39 observations, over-determining $\theta$ by factors 4 and 13. The same least-preferred-neighbour errors are injected at rates 0–0.3 into the structural reports only, the generating law is pure Gibbs, and each cell is repeated 20 times with common random numbers across rates, so the comparison across rates is paired. A structural-only 12-observation plan, without the anchor, is not a viable alternative: with three parameters and no continuous channel the likelihood is piecewise smooth and heavy-tailed (Section VII-B), so the estimate is already unreliable in the clean regime; the anchor is therefore part of both plans, as it is in the realistic case, since the design of Section V never recommends a purely structural plan at this budget.

**TABLE VI. Redundancy control (E7).** Medians over 20 repetitions; the 4× plan is over the eight topologies and the 13× plan over the seven that admit a 39-observation plan. Both plans share the continuous anchor and differ only in the structural block.

| Plan | $\lvert\mathcal{S}_\mathrm{S}\rvert$ | $\rho$ | bias | MSE |
|---|---|---|---|---|
| 4× | 12 | 0.0 | 0.239 | 0.088 |
| 4× | 12 | 0.1 | 0.240 | 0.092 |
| 4× | 12 | 0.2 | 0.242 | 0.098 |
| 4× | 12 | 0.3 | 0.247 | 0.112 |
| 13× | 39 | 0.0 | 0.214 | 0.075 |
| 13× | 39 | 0.1 | 0.220 | 0.079 |
| 13× | 39 | 0.2 | 0.259 | 0.111 |
| 13× | 39 | 0.3 | 0.261 | 0.119 |

![Fig. 6. Redundancy control (E7). Median absolute bias (a) and median MSE (b) against the gross-error rate for the 4× (12) and 13× (39 structural observations) plans, which share the same anchor.](figures/fig_redundancy.png){width=6.4in}

Three observations follow. *Redundancy lowers the clean-regime error, but only modestly*: at $\rho=0$ the 13× plan has median bias 0.214 against 0.239 and median MSE 0.075 against 0.088 — an 11–15% reduction — although both plans share the same 17 continuous observations; the extra 27 structural observations buy about one seventh of the error. *It does not flatten the contamination slope*: from $\rho=0$ to 0.3 the median MSE of the 4× plan rises from 0.088 to 0.112 and that of the 13× plan from 0.075 to 0.119, the paired median growth being ×1.31 against ×1.37; the curves cross near $\rho=0.15$, and at $\rho=0.3$ the 4× plan is marginally lower in both bias and MSE, the paired differences lying within $\pm0.05$ and changing sign. At a fixed contamination *fraction* the larger block contains more corrupted reports, which cancels the benefit of its redundancy. This is a negative result for the strong form of the redundancy–robustness hypothesis: structural redundancy buys precision, not a flatter degradation slope. *The anchor is what absorbs the errors*: both plans keep median MSE near 0.1 and bias near 0.25 at 30% contamination, because the continuous observations are unaffected by the corruption and over-determine $\theta$ on their own. Robustness to gross structural errors is therefore a property of the complete multimodal design, not of structural redundancy; the practical rule is to spend the first measurements on the continuous channel and treat structural redundancy as a precision investment, not as insurance. The exception is again Cesnet1993, whose structural catalogue has only 18 candidates: its "39" plan is a 6× plan, unidentified at that over-determination (median MSE 2.24 at $\rho=0$ and 11.9 at $\rho=0.3$), hence no entry in the 13× rows.

## H. Scalability

Figure 7 reports the cost of the whole pipeline on all eighteen topologies, from Cesnet1993 ($|V|=10$) to Kdl ($|V|=754$, $|E|=895$), separating catalogue construction — dominated by the all-pairs computation of Lemma 1 and the per-observation Fisher matrices — from selection by the lazy greedy of Section V-B; the per-topology timings are in the released results.

![Fig. 7. Scalability (E5). Wall-clock cost of catalogue construction and of submodular selection against network size, on eighteen topologies up to $|V|=754$.](figures/fig_scalability.png){width=3.4in}

The measured exponents are $t_{\mathrm{FIM}}\propto|V|^{0.83}$ and $t_{\mathrm{sel}}\propto|\mathcal{C}|^{1.31}$, both slightly better than the worst-case bounds of Section V-D, because Dijkstra's cost grows subquadratically on these sparse graphs and lazy evaluation removes most marginal-gain recomputations. On the largest network, 0.65 s suffices to build the catalogue of 2477 candidates and select 60 of them on a single core with no tuning. The information gain grows with network size (6.6 nats at $|V|=10$ against 19.4 nats at $|V|=754$) simply because a larger network offers more candidates per parameter, whereas the *efficiency* of the design (Section VII-C) is scale-free.

# VIII. Conclusion

This paper asked what can be learned about a routing protocol that is encrypted, undocumented, and observable only through a sparse record of behaviour, and which observations should be bought. The answer has four parts.

*The naive question is ill-posed, and provably so.* A routing table is piecewise constant in the parameters, so its derivative — and with it the Fisher information — vanishes almost everywhere (Proposition 1); any analysis that differentiates a hard decision is vacuous.

*A regularised observation model restores a computable theory.* Modelling the router as a Gibbs sampler over candidate next hops yields closed-form Fisher information for the three channels, with the envelope theorem turning the gradient of a shortest-path distance into an accumulation of per-link Jacobians along the shortest-path tree (Lemma 1, Proposition 2).

*Observation design becomes a submodular problem with a guarantee.* Conditional independence makes per-observation information additive and positive semidefinite, so Bayesian D-optimality is monotone submodular and greedy selection attains a $(1-1/e)$ fraction of the optimum, with a cost-aware variant at half that factor (Theorem 1, Corollaries 1–2). Empirically the greedy matches a local-search reference to within $0.02\%$ and beats topology-driven heuristics threefold; the selected set buys telemetry first and structural coverage afterwards, switching automatically when the telemetry catalogue is exhausted.

*The theory predicts efficiency, and the experiments say where it applies.* With a continuous channel present the maximum-likelihood estimator attains the Cramér–Rao bound; with structural observations alone it does not. Residual error at large budgets is bias, and gross reporting errors raise it sub-linearly (30% contamination costs 57% in bias), because the design over-determines each parameter by an order of magnitude; a contamination-aware estimator is therefore unnecessary at these volumes — a negative result — although the same machinery recovers the contamination rate. A controlled comparison holding the anchor fixed and varying only the structural block shows that 39 structural observations degrade no more slowly than 12 (paired MSE growth ×1.37 against ×1.31): structural redundancy buys precision, not protection, and what absorbs the gross errors is the anchored, well-conditioned set as a whole. Under explicit costs the density rule reaches 98–99.9% of the concave relaxation bound and up to 2.9 times the information per unit cost of a cost-blind cardinality rule.

*What is, and what is not, established.* Everything above is conditional on a parametric family and therefore of type (a); which family generated the data is type (b), where the two-family criterion of Section IV-D is only a first step and marginal-likelihood comparison is left as future work. The testbed bounds the empirical claims: the topologies are real and used in full, but the families are stylised versions of deployed protocols, so the claims concern properties of the observation model, not the state of any particular operational network. Each of three technical limitations — a unique shortest-path fixed point, a known feature vector, conditionally independent channels — is relaxed mechanically but not for free: the bound becomes a Schur complement, the additive decomposition and with it the submodularity guarantee is lost, and the envelope-theorem step must be replaced by differentiation through the protocol's own algorithm.

The broader point is methodological: for a system that cannot be opened, the useful question is not "what algorithm recovers the configuration" but "what is the cheapest set of measurements that makes the configuration recoverable at all" — and that question has a sharp answer: a bound, a design, and a certificate of how far from the bound any estimator must be. The same three-step pattern — regularise the observation model, compute the information, design the observations — applies to any black-box system observed only through its behaviour.
