---
title: "Observability of Black-Box Routing Protocols under Dual Observation Constraints: A Multimodal Fisher-Information Framework with Submodular Observation Design"
---

# Abstract

Private routing protocols deployed in tactical and industrial networks are deliberately opaque: their specifications are unpublished, their control messages are encrypted, and the operator is allowed neither to capture payloads nor to launch sustained active probes. What remains observable is a sparse, heterogeneous and asynchronous record of *behaviour* — partial routing tables, link-level telemetry on a few instrumented links, and coarse threshold events in device logs. This paper asks a question that precedes any inference algorithm: *given a parametric family for the routing metric, how much can ever be learned about such a protocol, and which observations should be collected to learn it?* We first show that the natural sensitivity analysis of a routing protocol is degenerate, because the routing table is a piecewise-constant function of the protocol parameters and its derivative therefore vanishes almost everywhere. We resolve this by modelling router decisions with a Gibbs likelihood whose temperature absorbs unmodelled tie-breaking, ECMP spraying and measurement error, and by propagating metric sensitivities through shortest-path trees with the envelope theorem. The resulting Fisher information is available in closed form for three heterogeneous channels — structural (routing decisions), physical (link telemetry) and semantic (log events) — and composes additively because the channels are conditionally independent given the parameters. We then formulate observation-set design as Bayesian D-optimality on the sum of per-observation information matrices, prove that the objective is monotone submodular, and obtain a linear-time greedy algorithm with a (1−1/e) guarantee together with a cost-aware variant. Experiments on ten real ISP topologies from the Internet Topology Zoo and four interpretable metric families show that (i) the empirical variance of the maximum-likelihood estimator tracks the Cramér–Rao bound to within a small factor once a continuous channel is present, (ii) the submodular design is never beaten and extracts 2.8–3.3 times the information of degree-, betweenness- and stratification-based placement from the same catalogue, buying telemetry first and structural coverage afterwards as the budget grows, and (iii) the estimator attains the bound only when a continuous channel is present; at the volumes the design recommends an anchored multimodal set absorbs gross errors in up to 30% of the reported next hops, whereas a controlled test in which only the size of the structural block varies shows that extra structural redundancy buys precision rather than a flatter degradation slope — it is the continuous anchor that absorbs the errors; and (iv) under explicit per-modality costs the density rule reaches 98–99.9% of the concave relaxation bound and up to 2.9 times the information per unit cost of a cost-blind greedy. Within a stated parametric family, the framework gives the first quantitative answer to "what is observable" for encrypted, undocumented routing protocols under measurement budgets; how to lift the analysis to an unknown functional form is left as an open problem.

**Index Terms**—Network observability, private routing protocols, Fisher information, Cramér–Rao bound, submodular optimization, observation-set design, network tomography.

# I. Introduction

Operator networks that support critical missions — military tactical internets, industrial control backbones, satellite constellations — have converged on a common design philosophy: replace interoperable standards with bespoke routing protocols whose specifications are withheld and whose control traffic is encrypted [1], [2]. The motivation is defensible. A protocol that nobody can read is a protocol that is hard to attack, and a routing decision that depends on classified link state is a routing decision that is hard to manipulate. The cost, however, is that the network becomes a black box precisely where transparency matters most. When a routing loop appears, when a slice starves, when an apparently healthy link is silently avoided, the operator has neither the packet-level evidence that classical deep packet inspection would supply [22] nor the protocol model that a digital twin would require [17].

Two constraints act simultaneously. The first is *endogenous*: the protocol is closed, so payload inspection and protocol reverse engineering, which assume that messages are at least partially parseable [16], [22], are unavailable. The second is *exogenous*: the measurement budget is constrained. In bandwidth- or spectrum-limited and latency-critical networks the constraint is a resource limit; in many tactical deployments the ban on sustained active probing is instead a security policy. The two differ in origin but not in consequence for the observer: the set of admissible measurements is fixed, finite and costly to enlarge, and the probing dimension that network tomography normally exploits [9], [18] is unavailable. We refer to this situation as *constrained measurement*. We use the phrase as a description of the scenario, not as a new class of systems: what defines the problem is an observation model — which measurements are admissible, at what cost and with what noise — rather than a label. The design question of Section V is therefore one of allocating a finite admissibility budget, whether that budget is set by bandwidth, by time or by policy.

Existing work attacks each constraint separately. Protocol reverse engineering recovers syntax and, more recently, state machines from plaintext traces [16]; network tomography infers internal link performance from end-to-end probes [9]; observability theory characterises which internal states can be reconstructed from a given set of measurements [1], [2]. None of these frameworks is designed for the conjunction. Observability theory, in particular, assumes that the system dynamics — here, the routing decision rule — are known up to numeric parameters. That assumption separates two questions that are often conflated. At the first level, (a), the functional form of the decision rule is known and only its parameters are unknown; identifiability, information and experiment design are classically posed at this level. At the second level, (b), the functional form itself is unknown and must be selected among competing families. This paper is about level (a). The operator may have learned the family from the protocol's lineage, from an earlier reverse-engineering study of a related version, or may simply commit to a family rich enough to contain the deployed rule; we make the family explicit in Section III-A. Level (b) is touched only through the discrimination objective of Section IV-D, which asks which observations best separate two *given* families; a full treatment of structure uncertainty is left as future work (Section VIII). We state this boundary at the outset because the strength of the analysis — closed-form Fisher information, a Cramér–Rao bound, a submodular design guarantee — depends on it.

This paper takes the position that, before designing an inference algorithm, one should determine what the available observations can possibly reveal. We therefore study the *observability* of the parameters of a private routing protocol under a multimodal but severely budgeted observation model, and we make four contributions.

A second boundary concerns the testbed. The four metric families evaluated in Section VII are publicly documented rules — additive, saturating, composite and power-law — that span the design space of deployed protocols, and the ISP topologies are public. They are not claims about any particular classified protocol. What is claimed is a property of the observation model: how much information a given set of next-hop reports, telemetry readings and log events carries about the parameters of a routing rule. That property depends on the graph and on the parametric family, not on whether the protocol is public or private. Public instances are what make the claim reproducible; the assumption that the deployed rule lies in the chosen family is precisely assumption (a) above, and we return to its limits in Section VIII.

*First*, we show that the obvious approach fails. The routing table is a piecewise-constant function of the protocol parameters: an infinitesimal change of a metric weight leaves every installed next hop unchanged, so the classical Fisher information — the derivative of the log-likelihood — is identically zero almost everywhere (Proposition 1). Any observability analysis built on naive sensitivity is therefore vacuous, which explains why the routing-inference literature reports uniqueness and identifiability results only for the *linear additive weight* case, where additional structural assumptions restore regularity [10], [19].

*Second*, we restore regularity by modelling the router as a Gibbs sampler over candidate next hops, with a temperature that absorbs tie-breaking, ECMP spraying, and mis-reporting. Under this model the routing Fisher information has a closed form in which the sensitivity of a candidate path is the sum of per-link metric sensitivities along that path, obtained by the envelope theorem applied to the shortest-path distance. We show that the resulting information depends on the network only through the geometry of competing shortest paths, and we characterise when an observation carries no information at all.

*Third*, we cast observation-set design as Bayesian D-optimality over the additive information contributed by each candidate observation, prove that the objective is monotone submodular, and obtain a greedy algorithm with the classical (1−1/e) guarantee, a lazy-evaluation variant that preserves the guarantee, and a cost-aware density rule with the corresponding knapsack bound. Because the three channels differ by an order of magnitude in per-observation information and by a factor of thirty in coverage, the design problem is genuinely non-trivial: the optimal plan mixes a handful of high-resolution physical measurements with a large number of coarse structural ones.

*Fourth*, we make the analysis operational. We derive analytic gradients for the full multimodal likelihood, which makes maximum-likelihood estimation cheap and removes finite-difference noise from the comparison against the bound; we give a parameter-free consistency check on a partially observed routing tree; and we ask — and answer negatively — whether a contamination model is needed to survive gross reporting errors. The answer matters because it locates the protection in the *design*: an anchored, well-conditioned observation set absorbs up to 30% of its structural entries being wrong, and the residual machinery earns its cost only when the budget is comparable to the parameter count. A controlled experiment that varies only the number of structural observations separates the candidate explanations: additional structural redundancy lowers the whole error curve, but the ability to absorb gross errors comes from the complete design — the continuous anchor together with over-determination — rather than from redundancy alone. We also report a cost-aware design experiment: with per-modality costs, the density rule reaches 98–99.9% of the concave relaxation bound and delivers up to 2.9 times the information per unit cost of a cardinality greedy that ignores costs.

All claims are supported by a reproducible artefact. The experimental suite uses ten real ISP topologies from the Internet Topology Zoo [12] and four interpretable metric families that span the design space of deployed protocols, including an EIGRP-style composite metric. The ten topologies are not a sample: they are every network in the Zoo collection with between 10 and 53 nodes, used in full by the design experiments and by fixed, paired subsets in the experiments that repeatedly fit the estimator (Section VII-A). Code, data and the exact seeds that regenerate every table are released with the paper.

The remainder is organised as follows. Section II reviews related work. Section III introduces the protocol abstraction and the three observation channels. Section IV develops the observability analysis. Section V formulates and solves the observation-set design problem. Section VI presents the estimator. Section VII reports experiments, and Section VIII concludes.

# II. Related Work

**Observability of complex networks.** The structural theory of network observability descends from the controllability duality of Liu *et al.* [1], who mapped controllability onto a maximum-matching problem on the graph. The dual question — which nodes must be instrumented to reconstruct the state — was formalised as a sensor-placement problem and solved either by convex relaxation [3] or by exploiting submodularity [4], [23]. Recent work has extended the structural viewpoint to nonlinear dynamics [7] and to transportation networks [8], has revisited observer-set selection for source inference in diffusion processes [6], has characterised minimal sensor sets for generic state and unknown-input observability [56], and has analysed randomized placement with observability assurance [31]. All of these formulations presuppose a known state-space model. In our setting the "model" is the unknown object, and the state is a discrete routing table; the observability question must therefore be posed at the level of *parameters of the decision rule* rather than of continuous state variables.

**Inference of routing behaviour.** The inverse problem of recovering IGP weights from observed forwarding is classical. Mahajan *et al.* showed that end-to-end measurements constrain link weights only up to large equivalence classes [10], and Buriol *et al.* formulated weight setting as a combinatorial optimisation problem [19]. Both assume a linear additive metric over a single known quantity, and both assume that the topology and the forwarding matrix are fully observed. More recent control-plane simulators, such as FastCAT, compute routing tables for multiple protocols from configurations [11], but they are used to *verify* a known configuration rather than to *infer* an unknown one. At the behavioural end, policy intent has been inferred from network metadata [58] and routing decisions have been learned with graph neural networks [59]; the object recovered there is a policy label or a forwarding action, not the metric that generates it. Our formulation generalises the metric from a linear form to a parametric family, allows partial observation of the forwarding matrix, and explicitly quantifies the residual ambiguity through the Cramér–Rao bound rather than declaring the problem ill-posed.

**Network tomography and telemetry.** Tomography infers internal link characteristics from end-to-end measurements [9], and topology inference from end-to-end measurements remains an active topic [18]. Classical tomography assumes a known, deterministic forwarding matrix; a recent line of work relaxes that assumption in different ways. Routing probabilities rather than single paths are used for undeterministic routing [38]; partial topology knowledge and dynamic routing are handled by a learning formulation [39]; routing-oblivious tomography estimates link performance with a flow-based generative model when the routing matrix is unknown [40]; measurements are chosen adaptively under probabilistic routing [41]; and topology and link parameters are inferred jointly from end-to-end or passive measurements [13], [42]. These works show that non-standard routing can be accommodated for *performance estimation*, but the routing process remains a nuisance to be averaged over or learned around. None of them asks how much the routing rule itself can be identified from the observations, nor designs the observation set to identify it. On the measurement side, telemetry has moved toward programmable data planes and in-band network telemetry [46]–[49], which raises the resolution of the physical channel without enlarging its coverage. Knowledge-defined networking and telemetry-driven architectures [20] close the loop by feeding measurements back into the control plane, and graph neural networks such as RouteNet [14], RouteNet-Erlang [43] and MAGNNETO [15] learn to predict performance from topology and routing. These works share with ours the problem structure of inferring internal state from behavioural observations, but their goal is prediction rather than a quantification of identifiability, and they take the routing configuration as a known input. Our work is complementary — it produces the missing input.

**Protocol reverse engineering and digital twins.** Protocol reverse engineering recovers message formats and field semantics from traffic [16]; recent work improves field inference from binary analysis [44] and proposes hybrid packet-field trees [45], while a recent survey of encrypted-traffic analysis documents the extent to which payload-level inference has been closed off by modern encryption [22]. Deep-learning approaches to traffic monitoring [21] operate on the same side of the encryption boundary. Digital twin networks [17], [50], [60] would in principle supply the missing model, but they presuppose that the protocol is known or that a high-fidelity emulation exists — the very assumption that fails here.

**Submodular observation selection.** The greedy guarantee for monotone submodular maximisation is due to Nemhauser *et al.* [5]; the observation-selection instantiation is due to Krause and Guestrin [23] and to Krause *et al.* [24]; the knapsack variant with per-item costs is due to Wolsey [27], with recent analyses revisiting the modified greedy for knapsack constraints [29], [54], [55] and extending the setting to lattice and multiple-knapsack variants [53]. Randomized greedy methods for weakly submodular sensor selection, with robustness considerations, are analysed in [30]. Submodularity has become a standard tool for sensor and monitor placement with observability guarantees [31], [56], for traffic sensor placement [8], and for distributed strategy selection [57]. D-optimal design has a long history in statistics [26], and Bayesian optimal design remains an active methodology [51], [52]. Our contribution is not a new combinatorial algorithm but the demonstration that the *routing* observation-selection objective falls into this class, which requires establishing that each candidate observation contributes an additive positive-semidefinite information matrix — a consequence of the conditional independence of the channels given the parameters.

**Fisher-information experiment design.** The closest methodological precedent is the line of work on Fisher-information-based experiment design for network tomography [36], [37]. Those papers quantify the information that end-to-end path measurements carry about link-level performance parameters such as loss rates and delays, and allocate measurement effort to maximise it; the observation model is additive over known paths, the routing matrix is known and fixed, and the parameter vector is the link metric itself. Our problem differs in the object being inferred — the parameters of the decision rule that *generates* the forwarding table, not the link metrics that the rule consumes — in the observation model (categorical next-hop reports whose hard-decision limit is non-differentiable, together with telemetry and threshold events), and in the central technical step: the routing table is piecewise constant in $\theta$, so naive Fisher information vanishes, and the Gibbs regularisation and the envelope-theorem propagation are what make the information computable. We therefore share the design logic of [36], [37] — information matrix, D-optimality, greedy selection — but neither their estimator nor their identifiability results: the questions they answer about link metrics do not transfer to the parameters of the rule.

# III. System and Observation Model

## A. Componentised abstraction of a private routing protocol

Let the network be an undirected graph $G=(V,E)$ with $|V|=n$ and $|E|=m$. Each link $e\in E$ is described by a feature vector $x_e\in\mathbb{R}^{d}$, whose components are the quantities a routing protocol may plausibly consume: one-way delay, loss probability, utilisation, and received signal-to-noise ratio. These features are *inputs*; they are not the protocol.

Deployed routing protocols, whatever their lineage, decompose into the same five functional blocks: neighbour discovery, link-metric evaluation, route advertisement, route storage, and route selection. Of these, only two leave a trace that an external observer can constrain: the metric evaluation, which maps $x_e$ to a scalar cost, and the selection rule, which turns costs into a forwarding table. Advertisement determines *when* the fixed point is reached, not *what* it is, and is therefore irrelevant to steady-state observability. We consequently abstract the protocol as the pair

$$ \mathcal{P}=(\theta,\,f_\theta),\qquad m_e = f_\theta(x_e), $$

where $m_e$ is the metric of link $e$ and $f_\theta$ belongs to a parametric family with parameter vector $\theta\in\Theta\subseteq\mathbb{R}^{d}$. Two points about (1) are assumptions rather than consequences. First, the functional form $f_\theta$ is assumed known up to $\theta$ — the level-(a) assumption of Section I; whether the deployed rule belongs to the family is a modelling question, addressed only through the discrimination objective of Section IV-D and revisited in Section VIII. Second, we assume the family is identifiable up to a positive scale, which is why the anchor below is fixed. The forwarding table is the fixed point of the selection rule,

$$ \mathrm{RT}_v(d)=\arg\min_{u\in N(v)}\big[m_{(v,u)}+D_\theta(u,d)\big], $$

$$ D_\theta(u,d)=\min_{\pi\in\Pi(u,d)}\sum_{e\in\pi}m_e, $$

where $N(v)$ is the neighbour set of $v$, $\Pi(u,d)$ is the set of paths from $u$ to $d$, and $D_\theta$ is the shortest-path distance under the induced metric. Equation (3) covers link-state protocols (which compute $D_\theta$ locally from a synchronised topology), distance-vector protocols (which compute it by relaxation), and hybrid designs, because all three converge to the same fixed point. Ties are resolved by an unspecified rule; we return to this in Section III-C.

Because a metric is defined only up to a positive scale, we adopt the convention $w_{\text{delay}}\equiv 1$ and estimate the remaining $d-1$ components; all reported parameters are therefore scale-normalised.

## B. Metric families

The abstraction is useful only if $f_\theta$ is rich enough to contain the protocols one meets in practice, and restrictive enough that the parameters are interpretable. We use four families, listed in Table I, that span the space from the textbook additive metric to a non-linear composite.

**TABLE I. Metric families used in the evaluation.** $d$, $l$, $u$, $s$ denote delay, loss, utilisation and SNR of a link; all features are normalised to $[0,1]$.

| Family | Expression | Free parameters | Motivated by |
|---|---|---|---|
| Additive linear | $m=w_1 d+w_2 l+w_3 u+w_4(1-s)$ | $w_2,w_3,w_4$ | OSPF / IS-IS style |
| Log-affine | $m=\sum_i w_i\log(1+x_i)$ | $w_2,w_3,w_4$ | saturating wireless metrics |
| Composite | $m=\big(w_1+w_2\frac{u}{1.05-u}\big)d+w_3\frac{l}{0.05}+w_4(1-s)$ | $w_2,w_3,w_4$ | EIGRP-style composite |
| Power law | $m=\sum_i w_i x_i^{p_i}$, $p=(1,\tfrac12,2,\tfrac32)$ | $w_2,w_3,w_4$ | heterogeneous exponents |

For every family the Jacobian $\nabla_\theta f_\theta(x_e)\in\mathbb{R}^{d-1}$ is available in closed form, which is what makes the analysis of Section IV tractable. The families are not merely illustrative: the additive family is the OSPF/IS-IS convention, the log-affine family captures saturating metrics used in wireless mesh networks, the composite family reproduces the EIGRP style in which a base cost is inflated by utilisation, and the power-law family covers metrics with heterogeneous exponents. All four are publicly documented rules; they are used as a reproducible testbed that spans the design space, not as claims about the protocol of any particular network (Section I).

## C. Multimodal observation channels

An observer in a constrained-measurement setting does not see $m$; it sees three kinds of by-product.

**Structural channel (S).** At a subset $V_S\subseteq V$ of routers the operator may read the installed next hop towards a set $D$ of destinations. This is the richest channel in coverage — every router can be queried — and the poorest in resolution, since a next hop is a categorical variable that aggregates all link metrics along the competing paths. A reported next hop is occasionally wrong, with probability $\varepsilon$, in which case the reported neighbour is uniform over $N(v)$. Writing $p_n$ for the Gibbs probability of neighbour $n$,

$$ p_n=\frac{\exp(-c_n/\tau)}{\sum_{u\in N(v)}\exp(-c_u/\tau)},\qquad c_n=m_{(v,n)}+D_\theta(n,d), $$

the reported distribution is the mixture

$$ \tilde p_n=(1-\varepsilon)\,p_n+\frac{\varepsilon}{|N(v)|}. $$

The temperature $\tau$ is not a fudge factor: it is the only place where ECMP spraying, tie-breaking and unmodelled policy enter, and it is calibrated once from a nominal protocol instance and then held fixed (Section III-D).

**Physical channel (P).** A fraction of links carries telemetry — timestamped probes, one-way-delay measurement, or interface counters — from which the metric of that link can be estimated with error. We model the report as

$$ y_e=m_e+\nu_e,\qquad \nu_e\sim\mathcal{N}(0,\sigma^2). $$

Physical observations are an order of magnitude more informative per sample than structural ones, but they are available on a small fraction of links.

**Semantic channel (M).** Device logs and alarms report threshold crossings: a maintenance alarm fires when the cost of a link exceeds a configured threshold $\kappa$. The report is a noisy indicator,

$$ \Pr[y_e=1]=(1-\delta)\,\sigma\!\left(\frac{m_e-\kappa}{s}\right)+\delta\left[1-\sigma\!\left(\frac{m_e-\kappa}{s}\right)\right], $$

with $\sigma(\cdot)$ the logistic function, slope $s$, and log-report error $\delta$. Semantic observations are cheap and widely available but carry information only for links operating near the threshold — a property the analysis makes precise and which motivates the cross-modal design.

The three channels are conditionally independent given $\theta$. This is the modelling assumption that drives the entire design methodology, and it is defensible: the physical measurement error is instrumentation noise, the semantic error is a logging error, and the structural error is a reporting error, with no common cause once $\theta$ is fixed.

## D. Calibration and discussion of assumptions

The noise scales $\tau$, $\sigma$, $\kappa$, $s$, $\delta$ and $\varepsilon$ are calibrated once, from the *nominal* protocol instance in which all metric weights equal one, and are then held fixed. This mirrors practice — an operator knows the resolution of its telemetry and the error rate of its logs — and it is what allows the Fisher information to depend on $\theta$ only through the mean response, the standard regularity condition of Cramér–Rao analysis [28].

Three assumptions deserve comment. First, we assume the routing fixed point is the unique shortest-path solution. Protocols with non-additive or policy-constrained metrics can violate this; the framework still applies, but $D_\theta$ must be computed by the protocol's own algorithm rather than by Dijkstra, and the envelope-theorem step of Section IV-B must be replaced by automatic differentiation through that algorithm. Second, we assume the feature vector $x_e$ is known. When it is not, the features become nuisance parameters and the bound must be marginalised; the resulting information is a Schur complement of the joint information matrix, which is a straightforward extension we do not pursue here. Third, we assume the three channels are conditionally independent; correlated logging and telemetry would require a joint covariance, which would break the additive decomposition of Section V but not the submodularity argument, provided the joint information matrix remains block-additive per observation.

# IV. Observability Analysis

## A. Why naive sensitivity vanishes

**Proposition 1.** *Suppose the structural observation is modelled as a hard decision, $\Pr[a=v\mid \theta]=\mathbb{1}[v=\mathrm{RT}_v(d)]$. Then the Fisher information of any finite set of structural observations is zero for almost every $\theta\in\Theta$.*

*Proof.* The map $\theta\mapsto \mathrm{RT}(d)$ is piecewise constant: it changes only when the argument of the minimum in (2) crosses a tie, i.e. on a set of $\theta$ of Lebesgue measure zero. On each open cell of the resulting partition the likelihood is constant, hence its gradient vanishes and so does the Fisher information, which is the covariance of the score. $\square$

Proposition 1 is the formal statement of an intuition that practitioners meet constantly: perturbing a weight by one percent changes nothing, so a local sensitivity analysis reports that the weight is unidentifiable — even when a global change of the weight would reroute half the network. The consequence is that identifiability results for routing metrics must either (i) restrict attention to the linear additive case and exploit the polyhedral structure of the feasible weight set [10], [19], or (ii) introduce a regularised observation model. We take route (ii), because route (i) cannot represent the composite and power-law families of Table I. The same logic underlies Fisher-information experiment design for tomography [36], [37], but there the observation model is already differentiable in the parameters (a known linear map from link metrics to path measurements); here the model itself must be regularised before it has a derivative, and the derivative that results is that of a decision rule rather than of a sum of link metrics.

## B. The routing Fisher information

Under the Gibbs model (4)–(5) the structural likelihood is differentiable in $\theta$, and its Fisher information at a single observation $(v,d)$ can be written explicitly. The key step is the sensitivity of a candidate path.

**Lemma 1 (path sensitivity).** *Let $\pi^\star(n,d)$ be a shortest path from $n$ to $d$ under $m$. Then, wherever the shortest path is unique,*

$$ \frac{\partial}{\partial\theta}\Big[m_{(v,n)}+D_\theta(n,d)\Big]=\nabla_\theta m_{(v,n)}+\sum_{e\in\pi^\star(n,d)}\nabla_\theta m_e . $$

*Proof.* The shortest-path distance is the minimum of finitely many linear-in-$m$ functions of the path, $D_\theta(n,d)=\min_\pi\sum_{e\in\pi}m_e$. By the envelope theorem (Danskin), the gradient of the minimum equals the gradient of the active branch, i.e. of the unique minimising path. $\square$

*Remark 1 (ECMP and ties).* When several shortest paths tie, $D_\theta$ is not differentiable in the classical sense. By Danskin's theorem its Clarke subdifferential is the convex hull of the gradients of the active branches, and the directional derivative along a perturbation $\delta\theta$ is the minimum of $\langle\nabla D_{\text{branch}},\delta\theta\rangle$ over the active branches. Lemma 1 should then be read with a subgradient in place of the gradient, selected by the branch that is active under the perturbation; at a tie the sensitivity of the candidate cost is a convex combination of the active branches, with weights set by the perturbation direction. The Gibbs model smooths the *selection* layer — the probability of choosing a neighbour is differentiable in $\theta$ — but it does not smooth the distance layer: $D_\theta$ remains a minimum of linear functions and its kinks persist inside $c_n$. The Fisher information (7) is therefore evaluated from the subgradients of the active branches, and the tied alternatives enter through the mixture weights $p_n$. Generically a tie occurs on a set of parameters of measure zero, so the distinction does not change the almost-everywhere statement of Proposition 1; it matters for ECMP, where ties persist over an open set because the protocol splits traffic deliberately.

Lemma 1 is what makes the analysis computable: a single all-pairs shortest-path computation yields, for every ordered pair, both the distance and the gradient of the distance, by accumulating per-link Jacobians along the shortest-path tree. The cost is $O(n\,(m\log n + n\bar\ell\,(d-1)))$ for average path length $\bar\ell$, i.e. a constant factor over Dijkstra.

**Proposition 2 (structural information).** *With $c_n$ and $\tilde p_n$ as in (4)–(5), let $g_n=\partial c_n/\partial\theta$ and $\bar g=\sum_n p_n g_n$. The Fisher information of the observation $(v,d)$ is*

$$ J_{v,d}=\frac{(1-\varepsilon)^2}{\tau^2}\sum_{n\in N(v)}\frac{p_n^{2}}{\tilde p_n}\,(g_n-\bar g)(g_n-\bar g)^{\top}. $$

*Proof.* For a categorical model the Fisher information is $\sum_n \tilde p_n^{-1}(\partial_\theta \tilde p_n)(\partial_\theta \tilde p_n)^\top$. From (4)–(5), $\partial_\theta\tilde p_n = -(1-\varepsilon)\tau^{-1}p_n(g_n-\bar g)$, and substituting gives (7). $\square$

Two structural facts follow immediately from (7). First, $J_{v,d}\succeq 0$ always, so information is additive and never destructive. Second, $J_{v,d}=0$ if and only if all candidate paths have identical sensitivity, i.e. $g_n=\bar g$ for every neighbour $n$ — which happens exactly when a router's choice is insensitive to the parameter in question, for instance at a degree-two router whose two candidate paths share the same downstream path. This identifies *uninformative observations* without any numerical experiment, and it is the mechanism behind the modality ablations of Section VII-E.

The physical and semantic channels contribute

$$ J^{\mathrm{P}}_{e}=\frac{1}{\sigma^2}\,\nabla_\theta m_e \nabla_\theta m_e^{\top}, $$

$$ J^{\mathrm{M}}_{e}=\frac{(\partial_\theta p_e)(\partial_\theta p_e)^{\top}}{p_e(1-p_e)}, $$

with $p_e$ the event probability in (6). Equation (9) makes explicit the regime in which semantic events are useful: the denominator $p_e(1-p_e)$ is largest at $p_e=\tfrac12$, i.e. for links whose metric sits near the configured threshold, and the numerator vanishes as the logistic saturates.

## C. Cramér–Rao bound, information gain and identifiability

Let $J_0$ be the precision of a Gaussian prior on $\theta$, and let $\mathcal{S}$ be a set of observations with information matrices $\{A_i\}_{i\in\mathcal{S}}$. The posterior precision is $J(\mathcal{S})=J_0+\sum_{i\in\mathcal{S}}A_i$, and the Cramér–Rao bound states that for any unbiased estimator

$$ \mathbb{E}\big[(\hat\theta-\theta)(\hat\theta-\theta)^\top\big]\succeq J(\mathcal{S})^{-1}. $$

The bound is the correct currency for observability: it says how precisely the protocol *can* be recovered, independently of the algorithm used, and it therefore separates "the data are insufficient" from "the algorithm is weak". Section VII-B tests empirically how tight (10) is, and finds that it is approached when at least one continuous channel is present.

The differential entropy of the Gaussian posterior is $\tfrac12\log\det(2\pi e J(\mathcal{S})^{-1})$, so the reduction in entropy attributable to $\mathcal{S}$ is

$$ \Delta(\mathcal{S})=\tfrac12\log\det\!\big(J_0+\textstyle\sum_{i\in\mathcal{S}}A_i\big)-\tfrac12\log\det J_0 , $$

which is measured in nats and is exactly the mutual information between $\theta$ and the observations under the linear-Gaussian approximation. We use $\Delta$ as the scalar figure of merit throughout; it is monotone in the Loewner order, so a set that dominates another in information always scores higher.

Finally, (10) also delivers an identifiability test that is cheap and exact within the model: $\theta$ is locally identifiable from $\mathcal{S}$ if and only if $J(\mathcal{S})$ is positive definite. A singular $J(\mathcal{S})$ has a null direction along which the observations cannot distinguish the parameters, and the corresponding eigenvector names the unidentifiable combination — a diagnosis that is far more informative than a failed optimisation.

## D. Distinguishing protocol families

Observability of parameters is not the same as observability of *structure*. An operator may not need the exact weights; it may need to know whether the protocol is additive or composite. For two candidate families with parameters $\theta_A,\theta_B$, the expected log-likelihood ratio accumulated over a set $\mathcal{S}$ is the sum of per-observation Kullback–Leibler divergences,

$$ \mathcal{D}(\mathcal{S})=\sum_{i\in\mathcal{S}}\mathrm{KL}\big(p(\cdot\mid\theta_A)\,\|\,p(\cdot\mid\theta_B)\big), $$

which follows from conditional independence. A set that is optimal for $\Delta$ need not be optimal for $\mathcal{D}$: parameter estimation rewards observations with large *gradients*, whereas discrimination rewards observations with large *separations*. We exploit this in Section VII-F to show that the same design machinery serves both objectives by substituting the per-observation matrix, and we report that the two optima differ systematically — a point that has, to our knowledge, not been made for routing protocols. The scope of (12) should be stated plainly: it is a *discrimination* criterion for two families whose parameter values are known, not a model-selection procedure for unknown parameters. Replacing each family by its marginal likelihood over $\theta$ — a composite hypothesis test — would be the natural next step and is not attempted here.

# V. Observation-Set Design

## A. Problem statement

Let $\mathcal{C}$ be the catalogue of admissible observations, each with information matrix $A_i\succeq 0$ and cost $c_i>0$ (a router query, a telemetry subscription, a log pull). Given a budget $B$, choose $\mathcal{S}\subseteq\mathcal{C}$ to maximise $\Delta(\mathcal{S})$:

$$ \max_{\mathcal{S}\subseteq\mathcal{C}}\ \log\det\Big(J_0+\sum_{i\in\mathcal{S}}A_i\Big)\quad \text{s.t.}\quad \sum_{i\in\mathcal{S}}c_i\le B. $$

Problem (13) is a cardinality- or knapsack-constrained D-optimal design. It is NP-hard in general [26], but it has structure that we now exploit.

Three remarks fix the meaning of (13) as used here. First, the design is *local*: each $A_i$ is evaluated at a nominal parameter $\theta_0$, while the parameters to be estimated are unknown. In the controlled experiments of Section VII, $\theta_0$ is the generating parameter of the instance — the standard local-design convention, which measures the information attainable at the truth — and the channel constants are those calibrated at the nominal protocol instance of Section III-D. In deployment $\theta_0$ would be supplied by a prior instance or a first-pass estimate; the robust variant of Section V-C covers the case $\theta_0\neq\theta$. Second, the costs $c_i$ are abstract; they may encode query time, bandwidth, licence fees or the operational risk of touching a device, and they need not be equal. Third, the catalogue $\mathcal{C}$ contains every admissible observation, including those with $A_i=0$. A zero-information observation has zero marginal gain, is never selected, and therefore does not affect the guarantee of Theorem 1, although it is counted in $|\mathcal{C}|$. In the ten-topology pool of Section VII no structural, physical or semantic candidate attains $A_i=0$ exactly — even a degree-two router's two candidate paths have distinct sensitivity vectors because their first links differ — but the semantic channel contains candidates whose information is numerically negligible (matrix norm down to $5\times10^{-6}$ for links far from threshold). The criterion of Section IV-B therefore prunes nothing in our pool, and $|\mathcal{C}|$ should be read as the number of admissible candidates; pruning would only reduce the cost of catalogue construction.

## B. Submodularity and the greedy guarantee

**Theorem 1.** *The set function $F(\mathcal{S})=\log\det(J_0+\sum_{i\in\mathcal{S}}A_i)$ is monotone and submodular on $2^{\mathcal{C}}$ whenever $J_0\succ 0$ and $A_i\succeq 0$.*

*Proof.* Monotonicity: $J_0+\sum_{i\in\mathcal{S}}A_i \preceq J_0+\sum_{i\in\mathcal{S}'}A_i$ in the Loewner order for $\mathcal{S}\subseteq\mathcal{S}'$, and $\log\det$ is nondecreasing on the cone of positive-definite matrices. Submodularity: for $\mathcal{S}\subseteq\mathcal{S}'$ and $j\notin\mathcal{S}'$, the marginal gain is $\log\det(I+(J_0+\sum_{i\in\mathcal{S}}A_i)^{-1/2}A_j(J_0+\sum_{i\in\mathcal{S}}A_i)^{-1/2})$, and the argument is Loewner-dominated when $\mathcal{S}$ is replaced by $\mathcal{S}'$; since $\log\det(I+\cdot)$ is concave and nondecreasing on the PSD cone, the marginal gain cannot increase. Hence $F(\mathcal{S}\cup\{j\})-F(\mathcal{S})\ge F(\mathcal{S}'\cup\{j\})-F(\mathcal{S}')$. $\square$

Theorem 1 is the routing-specific instantiation of a general result [23], [24]; its content here is that the *per-observation* information matrices of Section IV are positive semidefinite and additive, which the conditional-independence assumption guarantees. Two corollaries follow.

**Corollary 1 (cardinality budget).** *Greedy selection, which at each step adds the observation of largest marginal gain, returns a set $\hat{\mathcal{S}}$ with $F(\hat{\mathcal{S}})\ge(1-1/e)\,F(\mathcal{S}^\star)$ [5].*

**Corollary 2 (cost budget).** *With per-item costs, the density rule that maximises marginal gain per unit cost returns a set whose gain is at least $\tfrac12(1-1/e)$ of the optimum, and the bound is tight for the fractional relaxation [27].* Recent analyses sharpen the analysis of the modified greedy for knapsack constraints [29], [54], [55] and extend it to lattice and multiple-knapsack settings [53]; the constant is not the point here — the point is that the density rule is guaranteed to stay within a constant factor of the best integral plan, and Section VII-D measures how close it gets to the concave relaxation in practice.

Both corollaries require only oracle access to $F$, i.e. to $\log\det$ of a $(d-1)\times(d-1)$ matrix. Since $d\le 5$ in all our families, a marginal evaluation costs a few dozen floating-point operations, and the dominant cost is the construction of the catalogue itself — the all-pairs shortest-path computation of Lemma 1, performed once per protocol instance.

Lazy evaluation [25] exploits the diminishing-returns property to avoid recomputing marginal gains that cannot have increased; it preserves the guarantee of Corollary 1 while reducing the number of $\log\det$ evaluations by an order of magnitude on catalogues of $10^{3}$–$10^{4}$ items.

## C. Robust and multi-objective variants

Two practical refinements are worth stating because they are used in the experiments.

*Robust design.* If $\theta$ is only known to lie in an ambiguity set $\Theta_0$ — for instance because the protocol family has been identified but not its weights — the design should maximise the worst-case gain, $\max_{\mathcal{S}}\min_{\theta\in\Theta_0}\Delta(\mathcal{S};\theta)$. The inner problem is not submodular in $\mathcal{S}$ for a fixed $\theta$, but the outer maximisation of a minimum of submodular functions can be handled by the saturating greedy of Krause *et al.* [24], which retains a constant-factor guarantee when the ambiguity set is finite.

*Discrimination-aware design.* Replacing $A_i$ by the per-observation KL divergence of (12) yields a design that maximises structural discriminability; the same greedy algorithm applies. Submodularity, however, is now only local. When the two families' parameters are close, the KL divergence is approximated to second order by a Fisher-information quadratic form in the parameter difference, each per-observation contribution is a positive semidefinite quadratic form, and the submodularity argument of Theorem 1 carries over in this local sense. When the families differ substantially — additive versus power-law, for instance — the per-observation KL is no longer a quadratic form, the greedy still runs but the $(1-1/e)$ guarantee degrades to a heuristic, and the experiment of Section VII-F shows exactly this: the discrimination-optimal plan varies in efficiency across family pairs rather than behaving like a submodular optimum. This is the empirical counterpart of the local-approximation caveat.

## D. Complexity

Catalogue construction costs $O\big(n\,(m\log n+n\bar\ell(d-1))\big)$ plus $O(|\mathcal{C}|\,d^{2})$ for the per-observation matrices. Greedy selection costs $O(|\mathcal{C}|\,B\,d^{3})$ in the worst case and $O(|\mathcal{C}|\,d^{3}+B\log|\mathcal{C}|\,d^{3})$ with lazy evaluation. For the largest topology in our suite ($|V|=754$, $|E|=895$, $|\mathcal{C}|=2477$) the entire pipeline runs in 0.65 s on a single core, which makes the design usable interactively (Section VII-I).

# VI. Estimation under Noisy and Contaminated Observations

The design of Section V tells the operator what to collect; this section says what to do with it. Although the paper is primarily about observability, the Cramér–Rao analysis is only meaningful if an estimator attains it, and the estimator must survive the gross errors that real logs contain.

## A. Maximum likelihood with analytic gradients

Given observations $\{(i,y_i)\}_{i\in\mathcal{S}}$, the negative log-likelihood is

$$ \mathcal{L}(\theta)=-\sum_{i\in\mathcal{S}}\log p_i(y_i\mid\theta), $$

with the three channel likelihoods implied by (4)–(6). Because every channel is parameterised in closed form, the gradient is available analytically. For a structural observation at $(v,d)$ reporting neighbour $a$,

$$ \frac{\partial \mathcal{L}}{\partial\theta}=-\frac{(\partial_\theta \tilde p_a)}{\tilde p_a}=\frac{1-\varepsilon}{\tau}\,\frac{p_a}{\tilde p_a}\,(g_a-\bar g), $$

and the physical and semantic terms follow by differentiating (7)–(9). Analytic gradients matter for two reasons: they remove the finite-difference noise that would contaminate a comparison against a bound, and they make each likelihood evaluation cost one all-pairs shortest-path computation, so that a fit on a 160-observation problem with three restarts completes in 0.4 s on a single core (Section VII-A).

The likelihood is smooth but not convex, because changing $\theta$ can change which path is shortest. We therefore use L-BFGS-B [34] with box constraints from multiple starting points and retain the best terminal objective; three restarts suffice in all reported experiments. Even so, the finite-sample error distribution remains heavy-tailed, a point we quantify in Section VII-B.

## B. Consistency checking of a partial routing tree

A mis-reported next hop is not merely noise; it is often *inconsistent*. Following the reported next hops towards a destination must terminate at that destination, because a correct routing table is a tree per destination. A wrong entry either creates a cycle or diverts the walk into a router whose own reported next hop contradicts the first. This yields a parameter-free detector that requires no knowledge of $\theta$ and can be run before estimation.

The detector is precise but incomplete: an error that happens to point along a consistent path is invisible. We therefore combine it with a likelihood-based contamination filter in Section VI-C.

## C. Contamination-aware estimation

A mis-reported next hop is not Gaussian noise; it is an outcome generated by the wrong mechanism. The observation model should therefore be the contamination mixture already written in (5), with the uniform floor now interpreted as the error component and with $\varepsilon$ treated as an unknown *contamination rate* $\rho$. Contamination models of exactly this form, and the associated breakdown-point analysis, are the classical framework of robust statistics [32], [33]. Writing $q_n=1/|N(v)|$, the mixture likelihood is

$$ p_\rho(y\mid\theta)=(1-\rho)\,p_\theta(y)+\rho\,q_y , $$

whose stationarity conditions are solved by alternating expectation and maximisation. The expectation step computes the posterior probability that a report is genuine,

$$ w_j=\frac{(1-\rho)\,p_\theta(y_j)}{(1-\rho)\,p_\theta(y_j)+\rho\,q_{y_j}} , $$

the maximisation step re-estimates $\theta$ by weighted maximum likelihood, and the rate follows from the same weights,

$$ \hat\rho=1-\frac{1}{|\mathcal{S}_\mathrm{S}|}\sum_{j\in\mathcal{S}_\mathrm{S}}w_j , $$

where $\mathcal{S}_\mathrm{S}$ is the set of structural observations. Equations (16)–(18) are an iteratively reweighted maximum-likelihood scheme, but the weights now carry a probabilistic meaning — the posterior probability that a datum is genuine — instead of a heuristic Huber penalty, and they are bounded away from zero for genuine but improbable outcomes. That distinction matters empirically: hard trimming discards exactly the tail observations that constrain the model, whereas the mixture weights retain them with a small weight. Two by-products are worth noting. The estimated rate $\hat\rho$ is an operational diagnostic in its own right, since it measures how stale the reported routing state is; and the scheme reduces to ordinary maximum likelihood when $\hat\rho\to0$, so it cannot be worse than the plain estimator in the clean regime by more than the cost of the extra iterations.

The consistency detector of Section VI-B remains useful as a pre-filter, because it needs no estimate of $\theta$ and catches the structurally impossible entries — those that create a cycle — before any fitting is done.

It is worth stating in advance the regime in which (16)–(18) pays. The benefit of the mixture estimator decreases as the ratio of observations to parameters grows; when $J(\mathcal{S})$ is already strongly over-determined, as at the sizes the design recommends, the cost of down-weighting to remove bias can exceed its benefit, and the plain maximum-likelihood estimator is already sufficient. In that regime the main deliverable of the contamination-aware mechanism is the diagnostic $\hat\rho$ of the contamination rate, and Section VII-G confirms both halves of this prediction: the mixture estimator does not beat the plain one at an over-determination factor of thirteen, while $\hat\rho$ tracks the true rate with a stable offset.

# VII. Experiments

## A. Data, protocol instances and baselines

**Topologies.** All experiments use real ISP topologies from the Internet Topology Zoo [12], read from the published GraphML files without modification. The Zoo is a standard benchmark for topology-driven network research, and we use it so that the design is evaluated on real backbone structures rather than on synthetic graphs; the collection year of the topologies does not affect the validity of the Fisher-information framework, which applies to any given graph. The pool is defined by a deterministic size rule rather than by sampling: it is every network in the collection with $10\le|V|\le 53$, which yields exactly ten topologies (Cesnet1993, Ibm, Internetmci, AttMpls, BtNorthAmerica, Geant2012, Cernet, LambdaNet, Iris, BeyondTheNetwork); no random seed or stratification is involved. The design experiments (E2, E3, E6, E8) use all ten. The experiments that fit the estimator many times use fixed, hard-coded subsets of the pool — six topologies for E1 (Ibm, AttMpls, BtNorthAmerica, Geant2012, Cernet, BeyondTheNetwork) and eight for E4 and E7 (all but LambdaNet and Iris) — held identical across every configuration so that every comparison is paired; the subsets are a run-time budget, not a sampling decision, and are part of the released scripts. The scalability experiment (E5) uses all eighteen topologies in the collection with $|V|\le 754$, the largest being Kdl with $|V|=754$ and $|E|=895$.

**Link features.** The Zoo supplies connectivity and node geography but not link metrics, so the four features of Table I are synthesised following the convention of the topology-based tomography literature: the propagation delay of a link is $1.5$ times the great-circle distance between its endpoints divided by $2\times10^{5}\,\mathrm{km/s}$, plus a gamma-distributed queueing term; loss is Beta$(1.2,60)$ plus a length-dependent term, clipped to $[0,0.05]$; utilisation is Beta-distributed around a regime mean of $0.45$; and SNR is $\mathcal{N}(0.72,0.12^{2})$ clipped to $(0,1]$. Every column is then divided by its maximum, which is the same preprocessing an operator would apply before fitting a metric model. All draws use a per-topology seed, so the features are fixed across experiments and can be regenerated exactly.

**Protocol instances.** For each (topology, family) pair a parameter vector $\theta$ is drawn uniformly from $[0.25,1.75]^{d}$ with the anchor pinned to one, which keeps the induced metric within a factor of seven of the nominal one — the range in which a real operator's weights plausibly lie. The channel constants are calibrated once per instance from the nominal protocol (Section III-D) and then frozen: $\tau=0.30\,\overline{m}$, $\sigma=0.60\,\mathrm{sd}(m)$, $\kappa=\mathrm{median}(m)$, $s=\mathrm{sd}(m)$, $\delta=0.05$, $\varepsilon=0.05$. Instrumentation is limited to a fixed random 25% of links (physical) and 40% of routers (semantic), which is what makes the design problem non-trivial: on the ten topologies of E2–E8 the physical catalogue has 2–19 entries (mean 13) while the structural catalogue has 250–700, so the high-resolution modality saturates after a dozen observations. As stated in Section V-A, the Fisher matrices used for design are evaluated at the generating parameter of the instance, which is the local-design convention.

**Baselines.** Seven reference designs are re-implemented and run on the *same* catalogue and the same budget: (i) *degree* and (ii) *betweenness* rank links/nodes by a static centrality and take the top-$B$, which is the standard practice in network monitoring; (iii) *stratified* samples uniformly across degree strata; (iv) *random* is the unbiased control; (v) *A-optimal greedy* minimises $\mathrm{tr}\,J(\mathcal{S})^{-1}$ instead of $\log\det J(\mathcal{S})$, i.e. the classical convex-relaxation objective of Joshi and Boyd [3] solved greedily; (vi) *stochastic greedy* is the randomised variant of Mirzasoleiman *et al.* [35] with the recommended sampling rate; and (vii) *greedy + swap* adds a two-pass local-search refinement to our own greedy, which turns it into a near-optimal reference and therefore an upper benchmark rather than a competitor. Every method is evaluated by the same objective, so the comparison measures the design, not the implementation. The cost-aware experiment of Section VII-D adds two further references — a unit-cost cardinality greedy and its budget-feasible truncation — and the fractional relaxation bound defined there.

**Repetitions and artefact.** Every reported number is a mean or median over the topology set, and every stochastic quantity (parameter draws, observation noise, gross errors) uses fixed seeds; E1 uses 20 independent repetitions per cell, E4 ten, E7 twenty with common random numbers across contamination rates, and E8 is deterministic given the catalogue. The complete suite runs in under an hour on one desktop core; code, seeds and the exact commands that regenerate every table and figure are released with the paper.

## B. Is the bound attainable?

Table II reports, for the two families and the two observation designs, the Cramér–Rao standard deviation, the empirical RMSE, the ratio $\mathrm{MSE}/\mathrm{CRLB}$ and the median absolute bias, all as medians over the six topologies of E1. Figure 1 plots the same quantities against the budget.

**TABLE II. Efficiency of the maximum-likelihood estimator (E1).** Medians over six topologies and 20 repetitions; CRLB is the data-only bound $\big(\sum_{i\in\mathcal{S}}A_i\big)^{-1}$ and is expressed as a standard deviation.

| Family | Modalities | $B$ | CRLB (s.d.) | RMSE | MSE/CRLB | bias |
|---|---|---|---|---|---|---|
| Additive | S | 20 | 0.705 | 2.127 | 7.959 | 0.528 |
| Additive | S | 45 | 0.532 | 0.972 | 5.840 | 0.574 |
| Additive | S | 90 | 0.424 | 1.402 | 23.954 | 1.010 |
| Additive | S | 160 | 0.372 | 0.926 | 13.546 | 0.641 |
| Additive | S+P+M | 20 | 0.312 | 0.317 | 0.916 | 0.037 |
| Additive | S+P+M | 45 | 0.259 | 0.349 | 1.948 | 0.180 |
| Additive | S+P+M | 90 | 0.230 | 0.316 | 2.005 | 0.230 |
| Additive | S+P+M | 160 | 0.217 | 0.417 | 4.925 | 0.344 |
| Log-affine | S | 20 | 0.928 | 2.414 | 4.281 | 0.565 |
| Log-affine | S | 45 | 0.680 | 1.484 | 4.838 | 0.773 |
| Log-affine | S | 90 | 0.551 | 1.107 | 4.619 | 0.633 |
| Log-affine | S | 160 | 0.465 | 1.022 | 5.766 | 0.707 |
| Log-affine | S+P+M | 20 | 0.416 | 0.348 | 0.756 | 0.050 |
| Log-affine | S+P+M | 45 | 0.347 | 0.344 | 1.002 | 0.180 |
| Log-affine | S+P+M | 90 | 0.317 | 0.340 | 1.537 | 0.222 |
| Log-affine | S+P+M | 160 | 0.300 | 0.472 | 2.069 | 0.326 |

![Fig. 1. Cramér–Rao analysis (E1). (a) Empirical variance of the maximum-likelihood estimator against the data-only bound, for the structural-only and the multimodal catalogue. (b) Efficiency ratio; the structural-only design stays above the bound at every budget, while the multimodal design sits on it.](figures/fig_crlb.png){width=6.6in}

Three findings emerge.

*First, the structural channel alone does not attain the bound, and cannot.* Across budgets and families the efficiency ratio of the structural-only design ranges from 1.6 to 24 (median 3.2 for the additive family and 2.0 for log-affine), and the gap does not close as the budget grows — at $B=160$, with roughly 60 routers probed towards 15 destinations, the RMSE is still 0.9–1.0 against a predicted 0.37–0.47. The reason is not a weak optimiser but the geometry of the channel: a routing table constrains the parameters only through a set of inequalities, so the likelihood is piecewise smooth with many near-equivalent maxima, and the reported $B$ observations are far from independent once they share a destination. The bound describes the local curvature at the truth; the estimator lives in a landscape where that curvature is repeatedly interrupted.

*Second, adding one continuous channel is enough.* With physical and semantic observations in the catalogue the ratio drops to 0.8–4.9 (median 1.8 for additive, 1.2 for log-affine), and the RMSE tracks the predicted standard deviation to within a factor of two in all eight multimodal cells — and in none of the eight structural-only cells. The improvement is not a matter of adding many observations: at $B=20$ the multimodal design is already at the bound, while the structural design needs an order of magnitude more observations and still misses it. This is the quantitative version of the intuition that motivated the paper — resolution, not volume, is the binding constraint.

*Third, the residual error at large budgets is bias, not variance.* At $B=160$ the ratio rises again for the additive family (4.9) even though the variance is below the bound; the bias column shows why. The finite-sample error distribution of the routing MLE is heavy-tailed: in a minority of repetitions the likelihood admits several near-equivalent optima separated by a fraction of a parameter unit, and the multi-start strategy returns the one with the highest likelihood, which need not be the closest to the truth. The bound therefore predicts *efficiency* but not *reliability*, and a practitioner should treat a small number of large errors — not a broad spread — as the dominant failure mode. Section VII-G addresses exactly this regime.

## C. Observation-set design

Table III and Figure 2 compare the eight designs on all ten topologies and four families, at budgets from 5 to 60. The entries are the achieved information gain divided by the gain of our greedy on the same instance, so 1.000 is the reference and the local-search variant can slightly exceed it.

**TABLE III. Observation-set design (E2).** Ratio of the achieved $\Delta\log\det J$ to that of the submodular greedy, mean over ten topologies and four families; the last column is the mean absolute gain in nats.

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

The submodular greedy is never beaten: at every budget it matches or exceeds every competitor, and the local-search refinement changes the objective by less than $0.02\%$, which is the empirical counterpart of Corollary 1 — the greedy is already within the guarantee, so refinement has nothing to recover. The two algorithmic variants that also target $\log\det$ (stochastic greedy and A-optimal greedy) come within $2.6\%$ and $2.5\%$ respectively, with the gap concentrated at small budgets, where the choice of the first few observations matters most.

The gap to the *topology-driven* heuristics is what makes the design worth doing. Degree, betweenness and stratified sampling reach only 17–21% of the achievable gain at $B=5$ and 43–50% at $B=60$; averaging over budgets they deliver 30–36% of what the greedy achieves from the same catalogue. This is a factor of three in information for the same measurement effort, and it is systematic rather than incidental: centrality is a proxy for *where traffic is*, whereas the objective asks *where the parameters are constrained*, and the two questions have different answers. Random selection, which at least covers the catalogue uniformly, is substantially better than all three heuristics (46% on average), which is a useful caution: a principled heuristic with the wrong target is worse than no heuristic at all.

The composition panel explains the mechanism and is, to our knowledge, the first measurement of its kind for routing observability. At $B=5$ the selected set contains $4.5$ physical and $0.2$ structural observations on average — the design spends its entire budget on telemetry, and the five physical measurements it buys already deliver 10.6 nats — more than the structural catalogue reaches at any budget in our sweep, where it plateaus near 8 nats. As the budget grows the physical catalogue is exhausted (mean 13 entries) and the design switches to structural coverage: at $B=60$ the set is 39 structural, 12 physical and 5 semantic observations. The transition is automatic, and it is exactly the behaviour a human designer would want but would find hard to specify in advance, because the crossover depends on the instrumentation density of the particular network.

## D. Cost-aware design

Corollary 2 assumes that observations have different costs; Section VII-C used a cardinality budget, which is the special case of equal costs. We now make the costs explicit. A physical telemetry subscription is ten times as expensive as a structural query and a semantic log pull twice as expensive, i.e. $c_{\mathrm{phys}}:c_{\mathrm{struct}}:c_{\mathrm{sem}}=10:1:2$: a telemetry subscription needs an agent or a mirror port, a router query is a scripted read, and a log pull is cheap but not free. The ratios are illustrative, so the experiment is repeated at $20:1:2$ to check that the conclusion does not hinge on the exact numbers.

Three designs are compared on the same catalogue, the same ten topologies and the same four families, at cost budgets $W\in\{40,80,160\}$: (i) the density greedy of Corollary 2, which at each step adds the observation with the largest marginal gain per unit cost while the cumulative cost fits $W$; (ii) the unit-cost cardinality greedy of Section VII-C, run with an item budget equal to $W$ and otherwise ignoring costs; and (iii) the same greedy ordering truncated to the items that fit $W$. In addition we compute the concave relaxation $\max\{\log\det(J_0+\sum_i x_i A_i):0\le x_i\le 1,\ \sum_i c_i x_i\le W\}$, which contains every integral plan and therefore upper-bounds the achievable gain; it is solved by projected gradient ascent. Table IV and Figure 3 report the results.

**TABLE IV. Cost-aware design (E8).** Means over ten topologies and four families; costs are $10:1:2$ (physical:structural:semantic). The last column is the gain as a percentage of the concave relaxation bound; the cardinality greedy exceeds 100% because it violates the cost budget (its actual cost is shown in the cost column).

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

Three findings follow. *First, the density rule is close to the relaxation bound.* It reaches 98.1%, 99.7% and 99.9% of the bound at $W=40,80,160$; the truncated cardinality greedy reaches 95.0%, 97.3% and 98.3%. Both are far above the 31.6% worst-case factor of Corollary 2, so the guarantee is loose in this problem while the empirical behaviour is nearly optimal. The gap between the two budget-feasible rules is small but consistent: 3.1, 2.4 and 1.6 percentage points in favour of the density rule, because the truncated greedy commits to the highest-gain item even when a cheaper combination has a larger gain per unit cost.

*Second, ignoring costs is expensive.* The cardinality greedy with the same item budget spends 3.8, 2.4 and 1.7 times the budget at $W=40,80,160$ (cost 150.2 against 40, 193.1 against 80, 276.0 against 160). It does buy more information — 13.171 against 10.764 nats at $W=40$, a 22% gain — but at 3.8 times the cost, so its information per unit cost is 2.9 times lower at $W=40$ (0.094 against 0.269), 2.1 times lower at $W=80$ and 1.6 times lower at $W=160$. At $W=160$ the extra 4.6% of information costs 85% more. An operator who budgets by counting measurements rather than by costing them pays for the difference in the currency that matters.

*Third, the optimal mix shifts with cost.* At $W=40$ the density rule buys 2.0 physical, 1.8 semantic and 16.1 structural observations on average, whereas the cardinality greedy buys 12.1 physical, 2.8 semantic and 23.9 structural. Once the first few telemetry subscriptions have saturated the three-dimensional parameter space, the density rule trades expensive telemetry for structural coverage — the same saturation effect as in Section VII-C, now expressed in cost. At the steeper ratio $20:1:2$ the density rule still reaches 93.5%, 98.2% and 99.7% of the bound (the truncated greedy 83.8%, 92.3% and 96.0%), so its advantage widens with cost heterogeneity, as it should.

## E. Which modality carries what

Table V and Figure 4 report the modality ablation: the same greedy design applied to seven modality subsets, at four budgets, with the catalogue size and the number of selected observations alongside.

**TABLE V. Modality ablation (E3).** $\Delta\log\det J$ in nats, mean over ten topologies and four families; the last two columns are the catalogue size and the number of observations actually selected at $B=40$.

| Modalities | $B$=5 | 10 | 20 | 40 | $\lvert\mathcal{C}\rvert$ | $\lvert\mathcal{S}\rvert$ |
|---|---|---|---|---|---|---|
| S | 4.0 | 5.2 | 6.5 | 7.6 | 391 | 37.8 |
| P | 10.6 | 11.5 | 11.9 | 11.9 | 12 | 12.2 |
| M | 4.4 | 5.2 | 5.9 | 6.3 | 31 | 30.0 |
| S+P | 10.6 | 11.7 | 12.4 | 12.9 | 402 | 38.0 |
| S+M | 5.3 | 6.5 | 7.8 | 8.9 | 422 | 38.4 |
| P+M | 10.6 | 11.6 | 12.1 | 12.2 | 44 | 33.9 |
| S+P+M | 10.6 | 11.7 | 12.5 | 13.0 | 433 | 38.6 |

![Fig. 4. Modality ablation (E3). Information gain against budget for seven modality subsets, mean $\pm$ s.d. over topologies and families. The curves saturate because $\theta$ is only three-dimensional; what distinguishes the subsets is how fast they reach the plateau.](figures/fig_modality.png){width=3.5in}

*Per-observation value is ordered $P\gg M>S$; total value is ordered $S>M$.* A single physical observation carries about 2.1 nats at $B=5$, so twelve of them saturate the three-dimensional parameter space; the structural channel needs forty observations to deliver 7.6 nats, because each next-hop report aggregates an entire path and constrains only the *ranking* of candidate paths; the semantic channel is the weakest per observation (0.9 nats at $B=5$) but the second most abundant. The ordering reverses once coverage is taken into account: with 391 structural candidates against 12 physical ones, structural observation remains the only modality that can be scaled.

*Semantic events substitute for telemetry rather than complement it.* The marginal value of the semantic channel is 1.3 nats when it is added to the structural catalogue ($S+M$ versus $S$ at $B=40$) but essentially zero when it is added to a catalogue that already contains telemetry ($S+P+M$ versus $S+P$: 13.0 versus 12.9 nats). The reading is direct: log events carry the same coarse, threshold-level information that telemetry carries at high resolution, so once the resolution is paid for, the logs are redundant. For an operator who cannot instrument links — the common case in the constrained networks this paper targets — the semantic channel is nonetheless the cheapest way to more than double the information obtainable from structural reports alone, and this is a concrete, actionable finding rather than a null result.

*Saturation is a property of the parameter space, not of the network.* All seven curves flatten between $B=20$ and $B=40$. With $d-1=3$ free parameters, $\log\det J$ is bounded by the geometry of a three-dimensional ellipsoid, so no design can keep growing linearly. The practical consequence is that the design problem is worth solving precisely at small budgets: at $B=5$ the subsets span a factor of 2.6 in gain, at $B=40$ only a factor of 2.1, and between $S$ and $P$ the entire difference is decided in the first five observations.

## F. Estimation-optimal versus discrimination-optimal design

Section IV-D argued that a plan optimal for estimating $\theta$ need not be optimal for deciding *which* protocol is deployed. Table VI tests the claim: for each family pair we build two plans on the same catalogue at $B=40$, one maximising $\Delta$ (denoted $D$) and one maximising the summed KL divergence of (12) (denoted $K$), and evaluate both in both currencies.

**TABLE VI. Estimation-optimal versus discrimination-optimal design (E6).** Means over ten topologies; overlap is the fraction of observations the two plans share.

| Family pair | overlap | $\mathrm{KL}_{D}/\mathrm{KL}_{K}$ | $\Delta_{K}/\Delta_{D}$ | $\Delta_{D}$ (nats) | $\mathrm{KL}_{K}$ (nats) |
|---|---|---|---|---|---|
| additive vs. composite | 0.68 | 1.000 | 0.973 | 13.69 | 38804 |
| additive vs. log-affine | 0.57 | 0.880 | 0.945 | 13.69 | 52.5 |
| additive vs. power-law | 0.57 | 0.872 | 0.936 | 13.69 | 48.1 |
| composite vs. power-law | 0.55 | 0.951 | 0.943 | 11.55 | 1132 |

The two optima are genuinely different: the plans share only 55–68% of their observations, so a third to a half of the measurement effort is allocated differently depending on the question asked. The cost of asking the wrong question is asymmetric. A plan built for estimation recovers only 87–100% of the achievable discrimination — the penalty is largest for the pairs whose metrics are most similar (additive versus power-law, 87%), which are also the pairs that are hardest to tell apart and where the penalty matters most. A plan built for discrimination, conversely, recovers 94–97% of the achievable information for estimation in every pair. When only one plan can be afforded — the normal situation under a measurement budget — the discrimination-optimal plan is therefore the better single choice, because it is nearly efficient for both objectives while the reverse is not true. This asymmetry is a consequence of the geometry: separating two models rewards observations with large *responses*, and observations with large responses tend also to have large gradients, whereas the converse implication fails for links whose response is large but whose gradient is aligned with a direction the other links already constrain. The spread across pairs — 87.2% to 100% for the estimation-optimal plan — is also the empirical face of the local-approximation caveat of Section V-C: where the two families are far apart, the per-observation KL is not a quadratic form and the greedy's efficiency varies rather than being pinned by a submodular guarantee.

## G. Robustness to gross reporting errors

The next experiment asks what happens when a fraction $\rho$ of the reported next hops is simply wrong. The corruption we inject is the one a stale routing information base produces: the report names the *least* preferred neighbour — the backup path a policy would take if the metric had drifted — rather than a uniformly random one. For this experiment the generating law is set to pure Gibbs ($\varepsilon=0$ in (5)). That choice is deliberate: with a uniform floor present, a genuine outcome and a gross error both carry probability at least $\varepsilon/|N(v)|$, so contamination is unidentifiable at the level of a single datum and no estimator or detector could separate them. Removing the floor is what makes the question well posed.

Table VII and Figure 5 report, over eight topologies at $B=60$ (about 39 structural, 12 physical and 5 semantic observations) and ten repetitions, the median absolute bias, the median MSE, the detection precision, recall and $F_1$ of the residual rule, and the estimated contamination rate $\hat\rho$ returned by the mixture estimator of Section VI-C.

**TABLE VII. Gross reporting errors (E4).** Medians over eight topologies and ten repetitions; $\rho$ is the true contamination rate and $\hat\rho$ its estimate. Bias and MSE are per free parameter.

| $\rho$ | bias (MLE) | bias (mixture) | MSE (MLE) | MSE (mixture) | prec. | rec. | $F_1$ | $\hat\rho$ |
|---|---|---|---|---|---|---|---|---|
| 0.000 | 0.182 | 0.187 | 0.059 | 0.062 | 0.800 | 0.800 | 0.800 | 0.026 |
| 0.050 | 0.182 | 0.182 | 0.061 | 0.057 | 0.775 | 0.738 | 0.738 | 0.088 |
| 0.100 | 0.211 | 0.243 | 0.090 | 0.091 | 0.909 | 0.651 | 0.720 | 0.226 |
| 0.200 | 0.212 | 0.207 | 0.078 | 0.075 | 0.940 | 0.692 | 0.785 | 0.359 |
| 0.300 | 0.285 | 0.261 | 0.124 | 0.122 | 0.991 | 0.637 | 0.752 | 0.438 |

![Fig. 5. Robustness to gross reporting errors (E4). (a) Median absolute bias of the plain maximum-likelihood estimator and of the contamination-aware mixture estimator. (b) Median MSE. (c) Detection $F_1$ and the estimated contamination rate $\hat\rho$ against the true rate; the dotted line is $\hat\rho=\rho$.](figures/fig_robust.png){width=7.2in}

Three results, one of them negative, are worth reporting.

*Gross errors hurt, but far less than the constant-$d$ intuition suggests.* Raising the contamination from zero to 30% increases the median bias by 57% (0.182 to 0.285) and the median MSE by a factor of 2.1 (0.059 to 0.124). The growth is markedly sub-linear: the first 10% of contamination costs almost nothing, and the damage appears only once the corrupted entries are numerous enough to outvote the genuine ones in a direction. The mechanism is the observation ratio. With $d-1=3$ free parameters and $|\mathcal{S}_\mathrm{S}|\approx39$ structural observations, each parameter is over-determined by a factor of thirteen, so a small number of contradictory reports is absorbed by the fit rather than displacing it. This is the practical face of the high breakdown point that robust statistics predicts for low-dimensional problems [32], [33]. To separate the contribution of the design from that of the estimator, a companion run (same design, independent parameter draws, ten repetitions) repeated the $\rho=0.2$ experiment with a degree-ranked plan of the same size drawn from the same catalogue. The D-optimal plan's median MSE rises from 0.0419 to 0.0589, an increase of 41%, whereas the degree-ranked plan sits at 0.4024 without contamination and 0.4976 with it — an order of magnitude worse even before a single error is injected. The gap is present before any error is injected and persists at $\rho=0.2$; what the design changes is the *level* of the error, not the relative slope. Section VII-H isolates which ingredient of the design is responsible.

*The contamination-aware estimator does not improve on the plain one at this volume.* Its bias is 8% lower at $\rho=0.3$ (0.261 against 0.285) and its MSE is indistinguishable; at $\rho=0.1$ it is actually worse (0.243 against 0.211). The reason is that the two failure modes trade off exactly as the theory says they should: down-weighting corrupted data removes bias but also removes information, and with an over-determination factor of thirteen the bias being removed is already smaller than the variance being added. We report this because it delimits the regime in which the machinery of Section VI-C earns its cost: it is a small-sample tool, useful when the observation budget is comparable to the parameter count, and the design of Section V is specifically built to avoid that regime. What the mixture model does deliver unconditionally is the diagnostic $\hat\rho$.

*The contamination rate is recoverable, the individual datum is not.* The estimate $\hat\rho$ tracks the true rate across the whole range (0.026, 0.088, 0.226, 0.359, 0.438 against 0, 0.05, 0.1, 0.2, 0.3), with a roughly constant offset of $0.13$ and the correct slope. The offset is not an artefact of the optimiser but a structural limit: a genuine draw that happens to select an improbable neighbour is indistinguishable, from a single observation, from a corrupted one, so the mixture attributes part of the genuine tail to contamination and must over-estimate the rate to explain it. Detection precision rises with $\rho$ (0.80 to 0.99) while recall falls (0.80 to 0.64), which is the same trade-off seen from the decision side: at high contamination the flagged entries are almost certainly wrong, but many wrong entries resemble plausible ones. The operational reading is that $\hat\rho$ should be used as a *trend* indicator — it tells the operator whether the reported routing state is fresh — and not as an absolute error budget.

One negative observation about the parameter-free consistency check of Section VI-B belongs here. In the observation sets used above it is almost never triggered, because the D-optimal objective spreads structural observations across destinations: each destination is covered at only 2.6 routers on average, so a next-hop walk terminates before a cycle can close. Tree-consistency checking needs *depth* per destination, which is a different and largely complementary design objective; under an information-optimal plan the residual rule is the detector that remains available, which is why we report it rather than the cycle count.

One failure mode deserves explicit mention. On the smallest topology in the set (Cesnet1993, $|V|=10$) the catalogue contains only 25 admissible observations, so at $B=60$ the fit is effectively saturated and the estimator is unidentified: the median MSE is 0.83 even with no contamination at all. That instance inflates every mean in this experiment by an order of magnitude, which is why Table VII reports medians. The lesson generalises: the analysis of Section IV-C gives an exact identifiability test — positive definiteness of $J(\mathcal{S})$ — and it should be run before any estimation, since no estimator and no robustness scheme can compensate for a catalogue that is simply too small.

## H. Does redundancy buy robustness? A controlled test

The comparison of Section VII-G is between a D-optimal plan and a degree-ranked plan, and the two differ in many ways at once — composition, conditioning, anchoring and the number of structural observations. To isolate the contribution of structural redundancy we hold everything else fixed. On the eight instances of E4 (same seeds, catalogues and parameter draws) both plans share the same continuous anchor: the physical and semantic observations selected by the multimodal D-optimal plan at $B=60$. They differ only in the structural block, which is a prefix of one and the same structural-only D-optimal ordering truncated at 12 or 39 observations. With three free parameters the two blocks over-determine $\theta$ by factors 4 and 13. The same least-preferred-neighbour errors are injected at rates 0–0.3 into the structural reports only, the generating law is pure Gibbs as in E4, and each cell is repeated 20 times with common random numbers across rates, so that contamination at a higher rate is a superset of contamination at a lower rate and the comparison across rates is paired.

A structural-only 12-observation plan, without the anchor, is not a viable alternative: with three parameters and no continuous channel the likelihood is piecewise smooth and heavy-tailed (Section VII-B), and the maximum-likelihood estimate is already unreliable in the clean regime, so the comparison would confound redundancy with the failure of the estimator. The anchor is therefore part of both plans, which is also the realistic case — the design of Section V never recommends a purely structural plan at this budget.

**TABLE VIII. Redundancy control (E7).** Medians over 20 repetitions; the 4× plan is over the eight topologies and the 13× plan over the seven that admit a 39-observation plan. Both plans share the continuous anchor and differ only in the structural block.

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

![Fig. 6. Redundancy control (E7). Median absolute bias (a) and median MSE (b) against the gross-error rate for the 4× (12 structural observations) and 13× (39 structural observations) plans, which share the same continuous anchor.](figures/fig_redundancy.png){width=6.4in}

Three observations follow. *Redundancy lowers the clean-regime error, but only modestly.* At $\rho=0$ the 13× plan has median bias 0.214 against 0.239 and median MSE 0.075 against 0.088 — an 11–15% reduction — even though both plans share the same 17 continuous observations. The extra 27 structural observations buy about one seventh of the error.

*It does not flatten the contamination slope.* From $\rho=0$ to 0.3 the median MSE of the 4× plan rises from 0.088 to 0.112 and that of the 13× plan from 0.075 to 0.119; the paired per-topology median growth is ×1.31 against ×1.37. The two curves cross near $\rho=0.15$, and at $\rho=0.3$ the 4× plan is in fact marginally lower in both bias (0.247 against 0.261) and MSE (0.112 against 0.119); the paired differences at $\rho=0.3$ lie within $\pm0.05$ in MSE across topologies and change sign. At a fixed contamination *fraction* the larger structural block contains more corrupted reports in absolute terms — about 12 against 4 at $\rho=0.3$ — and that cancels the benefit of its redundancy. This is a negative result for the strong form of the redundancy–robustness hypothesis, and we report it as such: structural redundancy buys precision, not a flatter degradation slope.

*The anchor is what absorbs the errors.* Both plans keep median MSE near 0.1 and bias near 0.25 at 30% contamination, far below the structural-only behaviour of Section VII-B. The continuous observations are unaffected by the corruption and over-determine $\theta$ on their own; the structural block refines an estimate that is already anchored. Robustness to gross structural errors is therefore a property of the complete multimodal design — the anchor plus a well-conditioned set — rather than of structural redundancy alone. The practical rule is to spend the first measurements on the continuous channel and to treat structural redundancy as a precision investment, not as insurance against contamination.

The exception is again Cesnet1993, whose structural catalogue has only 18 candidates: its "39" plan is a 6× plan with 18 structural observations, and at that over-determination it is not identified — median MSE 2.24 at $\rho=0$ and 11.9 at $\rho=0.3$ — so it has no entry in the 13× rows. This is the same small-catalogue pathology as in Section VII-G, and the same lesson: check $J(\mathcal{S})$ before fitting.

## I. Scalability

Table IX and Figure 7 report the cost of the whole pipeline on all eighteen topologies, from Cesnet1993 ($|V|=10$) to Kdl ($|V|=754$, $|E|=895$). Two costs are separated: catalogue construction, which is dominated by the all-pairs shortest-path computation of Lemma 1 and the per-observation Fisher matrices, and selection, which is the lazy greedy of Section V-B.

**TABLE IX. Scalability (E5).** Wall-clock cost of catalogue construction and of submodular selection, single core, additive-linear family, $B=60$, 15 destinations.

| Topology | $\lvert V\rvert$ | $\lvert E\rvert$ | $\lvert\mathcal{C}\rvert$ | $t_{\mathrm{FIM}}$ (ms) | $t_{\mathrm{sel}}$ (ms) | gain (nats) |
|---|---|---|---|---|---|---|
| Cesnet1993 | 10 | 9 | 25 | 1.4 | 1.6 | 6.6 |
| Ibm | 18 | 24 | 261 | 14.6 | 19.8 | 13.3 |
| Internetmci | 19 | 33 | 282 | 14.2 | 20.1 | 14.1 |
| AttMpls | 25 | 56 | 414 | 21.4 | 40.1 | 15.5 |
| BtNorthAmerica | 36 | 76 | 594 | 29.6 | 66.6 | 15.9 |
| Geant2012 | 40 | 61 | 519 | 26.1 | 58.3 | 15.8 |
| Cernet | 41 | 58 | 486 | 18.7 | 46.4 | 14.1 |
| LambdaNet | 42 | 46 | 571 | 25.1 | 50.2 | 13.7 |
| Iris | 51 | 64 | 752 | 29.4 | 99.4 | 14.8 |
| BeyondTheNetwork | 53 | 65 | 467 | 19.5 | 30.4 | 15.4 |
| Forthnet | 62 | 62 | 237 | 11.6 | 40.4 | 14.5 |
| Telcove | 71 | 70 | 337 | 16.1 | 22.6 | 14.2 |
| Tw | 71 | 115 | 1059 | 61.5 | 211.3 | 16.7 |
| GtsCe | 149 | 193 | 1810 | 83.8 | 343.8 | 17.5 |
| Colt | 153 | 177 | 1185 | 63.5 | 146.1 | 16.8 |
| UsCarrier | 158 | 189 | 1851 | 83.8 | 307.9 | 17.8 |
| Cogentco | 197 | 243 | 1786 | 79.6 | 469.1 | 18.6 |
| Kdl | 754 | 895 | 2477 | 106.6 | 540.2 | 19.4 |

![Fig. 7. Scalability (E5). Wall-clock cost of catalogue construction and of submodular selection against network size, on eighteen topologies up to $|V|=754$.](figures/fig_scalability.png){width=3.4in}

The measured exponents are $t_{\mathrm{FIM}}\propto|V|^{0.83}$ and $t_{\mathrm{sel}}\propto|\mathcal{C}|^{1.31}$, both slightly better than the worst-case bounds of Section V-D, because Dijkstra's cost grows subquadratically on these sparse graphs and because lazy evaluation removes most marginal-gain recomputations. The practical figure is the end-to-end time on the largest network: 0.65 s to build the catalogue of 2477 candidate observations and select 60 of them, on a single core, with no tuning. A design loop that a human can run interactively therefore remains available at the scale of a national backbone, which is the size at which these questions are actually asked.

Two caveats belong here. First, the catalogue is linear in the number of destinations times the number of nodes, so a full all-pairs design (every ordered pair as a destination) multiplies $|\mathcal{C}|$ by roughly $|V|/15$; at $|V|=754$ that is a catalogue of about $10^{5}$ entries and a selection time of tens of seconds, still tractable but no longer interactive. Second, the information gain itself grows with network size (6.6 nats at $|V|=10$ against 19.4 nats at $|V|=754$ at the same budget) simply because a larger network offers more candidate observations per parameter; the *efficiency* of the design, which is what Section VII-C measures, is scale-free.

# VIII. Conclusion

This paper asked what can be learned about a routing protocol that is encrypted, undocumented, and observable only through a sparse and heterogeneous record of behaviour, and which observations should be bought to learn it. The answer has four parts.

*The naive question is ill-posed, and provably so.* A routing table is a piecewise-constant function of the protocol parameters, so its derivative — and with it the Fisher information — vanishes almost everywhere (Proposition 1). Any observability analysis that differentiates a hard decision is therefore vacuous, which is why the routing-inference literature has been confined to the linear additive case where polyhedral structure supplies regularity by other means.

*A regularised observation model restores a computable theory.* Modelling the router as a Gibbs sampler over candidate next hops, with a temperature that absorbs tie-breaking, ECMP and mis-reporting, yields a closed-form Fisher information for three heterogeneous channels: routing decisions, link telemetry, and threshold events in device logs. The key computational ingredient is the envelope theorem, which turns the gradient of a shortest-path distance into an accumulation of per-link Jacobians along the shortest-path tree and makes the whole analysis a constant factor more expensive than Dijkstra (Lemma 1, Proposition 2).

*Observation design becomes a submodular problem with a guarantee.* Because the channels are conditionally independent given the parameters, per-observation information is additive and positive semidefinite, so Bayesian D-optimality is monotone submodular and greedy selection attains a $(1-1/e)$ fraction of the optimum, with a cost-aware variant at half that factor (Theorem 1, Corollaries 1–2). Empirically the greedy matches a local-search reference to within $0.02\%$ and beats topology-driven heuristics by a factor of three in information at identical cost; the selected set spends its first observations on telemetry and its later ones on structural coverage, switching automatically when the telemetry catalogue is exhausted.

*The theory predicts efficiency, and the experiments say where it applies.* With a continuous channel present the maximum-likelihood estimator attains the Cramér–Rao bound; with structural observations alone it does not, and cannot, because the likelihood is then constrained only by ranking inequalities and admits many near-equivalent optima. The residual error at large budgets is bias rather than variance, and gross reporting errors raise that bias sub-linearly: a contamination rate of 30% costs 57% in bias, because the design over-determines each parameter by an order of magnitude and absorbs the contradiction. A contamination-aware estimator is therefore unnecessary at the volumes the design recommends — a negative result we report — although the same machinery recovers the contamination rate itself, which is the operationally useful quantity. A controlled comparison that holds the continuous anchor fixed and varies only the length of the structural block locates the source of that robustness: 39 structural observations degrade no more slowly than 12 (paired MSE growth of a factor 1.37 against 1.31 over the same contamination range), so structural redundancy buys precision, not protection; what absorbs the gross errors is the anchored, well-conditioned set as a whole. Under an explicit cost budget the density rule of Corollary 2 reaches 98–99.9% of the concave relaxation bound at the three budgets tested and returns up to 2.9 times the information per unit cost of a cost-blind cardinality rule, which is the empirical content of the knapsack guarantee.

*What is, and what is not, established.* Everything above is conditional on a parametric family. The observation model (5) presumes that a routing decision is a Gibbs draw over a metric of known functional form, with $\theta$ entering through a known feature map, so the results are of type (a): given a family, the information matrix, the bound, the design and its guarantees follow, and the experiments confirm them on instances of four families. The harder question — which family, or which functional form, generated the data — is of type (b). Section IV-D takes a first step with a two-family discrimination criterion, but that criterion assumes both families known and their parameters fixed; it is a discrimination criterion, not a model-selection procedure. Comparing marginal likelihoods over $\theta$ for a composite hypothesis, or selecting among a continuum of functional forms, is left as future work, and the reader should take a negative result about an estimator as a statement about a given family rather than about routing protocols in general.

*The test bed bounds the empirical claims.* All experiments instantiate publicly documented metric families on public ISP topologies and sample from the observation model of Section III. The topologies are real and are used in full, but their collection vintage is irrelevant to the framework, which holds for any given graph; the families are stylised versions of deployed protocols. The empirical claims are therefore about the properties of the observation model — the tightness of the bound, the shape of the design, the sub-linearity of contamination damage — and not about the state of any particular operational network. Validation against measurements from a live control plane, with an unknown functional form and genuine reporting errors, is the natural next test and is not attempted here.

Three technical limitations delimit the contribution further. The framework assumes the routing fixed point is the unique shortest-path solution; protocols with non-additive metrics or policy constraints require the envelope-theorem step to be replaced by differentiation through the protocol's own algorithm, which is mechanical but not free. The feature vector $x_e$ is assumed known; when it is not, the features become nuisance parameters and the bound must be marginalised, which turns the information matrix into a Schur complement and changes the design objective. Finally, the three channels are assumed conditionally independent; correlated logging and telemetry would break the additive decomposition and with it the submodularity argument, although the design could still be carried out by greedy search without the guarantee.

The broader point is methodological. For a system that cannot be opened, the useful question is not "what algorithm recovers the configuration" but "what is the cheapest set of measurements that makes the configuration recoverable at all", and that question has a sharp answer — a bound, a design, and a certificate of how far from the bound any estimator must be. The same three-step pattern — regularise the observation model, compute the information, design the observations — applies to any black-box system observed only through its behaviour, from industrial control planes to learning-enabled autonomous stacks, and we expect the routing instantiation presented here to be the first of several.
