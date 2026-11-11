---
title: Your Reverse-KL Is Not Mode-Seeking
description: >
  "Reverse KL is mode-seeking, forward KL is mode-covering" is textbook folklore that does not
  describe the token-level objectives used to distill and align language models. The bottleneck
  that actually matters is *cross-context coupling*, and it predicts a different failure mode.
image: /assets/img/blog/reverse-kl-is-not-mode-seeking/fig_minillm_3peak.svg
hide_image: true
comments: false
---

<style>
.kl-quote { font-size: .9em; }
.kl-quote footer { font-size: .85em; text-align: right; opacity: .75; margin-top: -.5rem; }
.kl-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin: 1.5rem 0; }
.kl-grid figure { margin: 0; }
.kl-grid figure img { width: 100%; }
@media (max-width: 40em) { .kl-grid { grid-template-columns: 1fr; } }
.kl-schematic td, .kl-schematic th { white-space: nowrap; font-size: .9em; }
.kl-bar { display: inline-block; height: .7em; background: var(--accent-color); vertical-align: baseline; margin-right: .3em; border-radius: 2px; }
.kl-quiz { border: 1px solid var(--border-color); border-radius: .5rem; padding: 1rem 1.25rem; margin: 1.5rem 0; }
.kl-quiz-cols { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
@media (max-width: 40em) { .kl-quiz-cols { grid-template-columns: 1fr; } }
.kl-quiz fieldset { border: 0; padding: 0; margin: 0; min-width: 0; }
.kl-quiz legend { font-weight: bold; margin-bottom: .5rem; }
.kl-opt { display: flex; gap: .5rem; align-items: flex-start; padding: .4rem .5rem; margin: 0 0 .3rem; border-radius: .25rem; border: 1px solid transparent; cursor: pointer; font-size: .9em; line-height: 1.35; }
.kl-opt:hover { background: var(--gray-bg); }
.kl-opt input { margin-top: .25em; flex: none; }
.kl-reveal-btn { display: inline-block; margin-top: .75rem; padding: .5rem 1.25rem; border-radius: .25rem; background: var(--accent-color); color: #fff !important; font-weight: bold; cursor: pointer; text-decoration: none !important; }
.kl-answer { display: none; margin-top: 1rem; border-top: 1px solid var(--border-color); padding-top: 1rem; }
.kl-reveal-toggle:checked ~ .kl-answer { display: block; }
.kl-reveal-toggle:checked ~ .kl-reveal-btn { display: none; }
.kl-reveal-toggle:checked ~ .kl-quiz-cols .kl-opt { cursor: default; pointer-events: none; }
.kl-reveal-toggle:checked ~ .kl-quiz-cols .kl-correct { background: rgba(46, 160, 67, .15); border-color: rgb(46, 160, 67); }
.kl-reveal-toggle:checked ~ .kl-quiz-cols .kl-opt:not(.kl-correct):has(input:checked) { background: rgba(215, 58, 73, .12); border-color: rgb(215, 58, 73); text-decoration: line-through; }
.kl-refs { list-style: none; padding-left: 1.5rem; font-size: .85em; }
.kl-refs li { text-indent: -1.5rem; margin-bottom: .4rem; }
.kl-refs li:target { background: var(--gray-bg); }
</style>

In the past few years, reverse KL has become a common objective for on-policy distillation and its variants[^opd], and a common regularizer in RL post-training[^rl]. As a motivation, these papers refer to the "folklore" that *reverse KL is mode-seeking, whereas forward KL is mode-covering*.
{:.lead}

It is worth seeing how uniformly this is stated:

> Minimizing reverse KLD has been shown to cause the **mode-seeking** behavior in generative modeling, where $$q_\theta$$ assigns high probabilities to $$p$$'s large modes and ignore the small ones.
>
> <footer>— <a href="#ref-gu2024minillm">Gu et al. (2024)</a>, <em>MiniLLM: Knowledge Distillation of Large Language Models</em></footer>
{:.kl-quote}

> Given model capacity mismatch, when approximating $$P(C)$$ using a distribution $$Q_\theta(C)$$, minimizing the reverse and forward KL results in **mean and mode-seeking** behavior.
>
> <footer>— <a href="#ref-agarwal2024gkd">Agarwal et al. (2024)</a>, <em>On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes</em></footer>
{:.kl-quote}

> RKL distillation has the opposite problem, known as **mode collapsing**, where the student only learns one or a few modes of the teacher distribution. This is because the RKL loss would be large, if $$q_\theta(Y')$$ is high but $$p(Y')$$ is low for some $$Y'$$.
>
> <footer>— <a href="#ref-wen2023fdistill">Wen et al. (2023)</a>, <em>f-Divergence Minimization for Sequence-Level Knowledge Distillation</em></footer>
{:.kl-quote}

> [The reverse KL objective] penalizes generated tokens that the teacher considers unlikely, but ignores teacher modes that the student does not visit. It induces **mode-seeking** behavior, encouraging the student to concentrate probability mass on a single high-likelihood mode of the teacher while ignoring others.
>
> <footer>— <a href="#ref-jin2026entropy">Jin et al. (2026)</a>, <em>Entropy-Aware On-Policy Distillation of Language Models</em></footer>
{:.kl-quote}

> …the reverse KL$$(p \,\Vert\, q)$$ is well-known to have a **mode-seeking** effect, steering policy $$p$$ to produce generations that have a high likelihood according to $$q$$. While the forward KL may produce **over-spread distributions**, the backward KL can lead to policy and entropy collapses.
>
> <footer>— <a href="#ref-sessa2024bond">Sessa et al. (2024)</a>, <em>BOND: Aligning LLMs with Best-of-N Distillation</em></footer>
{:.kl-quote}

> [Reverse KL] is **"mode seeking"**: it learns one specific behavior (the teacher's) instead of spreading its distribution across several suboptimal options.
>
> <footer>— <a href="#ref-lu2025onpolicydistillation">Lu & Thinking Machines Lab (2025)</a>, <em>On-Policy Distillation</em></footer>
{:.kl-quote}

But is it true? Let's find out with a little quiz.


## A quiz {#quiz}

The setting is knowledge distillation, stripped to its bones.

- A **teacher** knows 10,000 book → author pairs because it can see them: it is `Qwen2.5-3B-Instruct` with a short list containing the queried book in its prompt (*open book*). It is instructed to answer with the author, or with `unknown` if the book is not in the list.
- A **student**, the base model `Qwen2.5-3B`, is asked *By whom was ⟨book⟩ written?* without the list (*closed book*). To match the teacher, it has to internalize all 10,000 associations.
- Two innocuous sentences in the teacher's prompt (a warning that the list may contain transcription errors, and a demonstration of answering `unknown`) make the teacher hedge a little. In *every* context, it keeps a sliver of probability on `unknown`.

Schematically, the teacher's first-token distribution looks like this:

<table class="kl-schematic">
  <thead>
    <tr><th>Context</th><th>author<sub>1</sub></th><th>author<sub>2</sub></th><th>author<sub>3</sub></th><th><code>unknown</code></th></tr>
  </thead>
  <tbody>
    <tr><th>“By whom was ⟨book<sub>1</sub>⟩ written?”</th><td><span class="kl-bar" style="width:5em"></span>≈97%</td><td>10<sup>−7</sup></td><td>10<sup>−7</sup></td><td>10<sup>−3</sup>–10<sup>−2</sup></td></tr>
    <tr><th>“By whom was ⟨book<sub>2</sub>⟩ written?”</th><td>10<sup>−7</sup></td><td><span class="kl-bar" style="width:5em"></span>≈97%</td><td>10<sup>−7</sup></td><td>10<sup>−3</sup>–10<sup>−2</sup></td></tr>
    <tr><th>“By whom was ⟨book<sub>3</sub>⟩ written?”</th><td>10<sup>−7</sup></td><td>10<sup>−7</sup></td><td><span class="kl-bar" style="width:5em"></span>≈97%</td><td>10<sup>−3</sup>–10<sup>−2</sup></td></tr>
  </tbody>
</table>

In numbers, the teacher is a near-oracle with a small, heavy-tailed hedge:

| First-token probability | Median | Arithmetic mean | Geometric mean |
|:--|--:|--:|--:|
| P(correct author) | 0.99997 | 0.9796 | 0.8983 |
| P(`unknown`) | $$1.4 \times 10^{-6}$$ | $$6.9 \times 10^{-3}$$ | $$6.4 \times 10^{-7}$$ |

Teacher first-token statistics under the training prompts, pooled over 5 seeds (10,000 prompts per seed). P(`unknown`) sums the `unknown` and `Unknown` first tokens.
{:.figcaption}

We now distill the student from this teacher with an exact, full-vocabulary KL divergence on the answer tokens, once with **forward KL** and once with **reverse KL**, for 10 epochs with per-method tuned hyperparameters. What do you expect to happen?

<form class="kl-quiz" onsubmit="return false">
<input type="checkbox" id="kl-reveal" class="kl-reveal-toggle" hidden>
<div class="kl-quiz-cols">
  <fieldset>
    <legend>Forward-KL student</legend>
    <label class="kl-opt"><input type="radio" name="kl-fkl"><span>Training diverges.</span></label>
    <label class="kl-opt"><input type="radio" name="kl-fkl"><span>It answers <code>unknown</code> for every book.</span></label>
    <label class="kl-opt"><input type="radio" name="kl-fkl"><span>It learns a smoothed version of the teacher: for each book it spreads its probability mass over many authors.</span></label>
    <label class="kl-opt kl-correct"><input type="radio" name="kl-fkl"><span>It learns the right author for every book.</span></label>
  </fieldset>
  <fieldset>
    <legend>Reverse-KL student</legend>
    <label class="kl-opt"><input type="radio" name="kl-rkl"><span>Training diverges.</span></label>
    <label class="kl-opt kl-correct"><input type="radio" name="kl-rkl"><span>It answers <code>unknown</code> for every book.</span></label>
    <label class="kl-opt"><input type="radio" name="kl-rkl"><span>It learns a smoothed version of the teacher: for each book it spreads its probability mass over many authors.</span></label>
    <label class="kl-opt"><input type="radio" name="kl-rkl"><span>It learns the right author for every book.</span></label>
  </fieldset>
</div>
<label for="kl-reveal" class="kl-reveal-btn">Reveal the answer</label>
<div class="kl-answer">
<div class="kl-grid">
<figure>
  <img src="/assets/img/blog/reverse-kl-is-not-mode-seeking/val_nll_e3.png" alt="Validation NLL of the correct author">
  <figcaption>Validation NLL of the correct author under a paraphrased prompt (mean ± std over 5 seeds). Lower is better.</figcaption>
</figure>
<figure>
  <img src="/assets/img/blog/reverse-kl-is-not-mode-seeking/val_p1_unknown_e3.png" alt="Mean first-token probability of unknown">
  <figcaption>Mean first-token probability of <code>unknown</code> under the validation prompt. The teacher's own average is 0.69%.</figcaption>
</figure>
</div>
<p><strong>Forward KL learns the mapping.</strong> Its validation loss tracks the SFT baseline all the way down, and its P(<code>unknown</code>) settles at 1–2%, close to the teacher's own hedge.</p>
<p><strong>Reverse KL never does.</strong> Its validation loss plateaus an order of magnitude higher, while its first-token probability of <code>unknown</code> climbs monotonically to 30–45%: fifty times the teacher's average hedge, in a setting where the teacher almost never says <code>unknown</code>. One step up the learning-rate grid, the collapse is near-total within a single epoch (P(<code>unknown</code>) = 0.998).</p>
<p>The folklore gets this backwards. It would call the forward-KL student the blurry, over-spread one and the reverse-KL student the sharp one that commits to the teacher's dominant mode. Instead, reverse KL committed to a token that is a mode of <em>no</em> teacher distribution.</p>
</div>
</form>

In the rest of this post, we

1. trace the folklore to its origin and show why it does not transfer to modern language-model post-training ([The folklore](#folklore));
2. propose an alternative framework, based on a decomposition of the expressivity bottleneck into an *output-space* bottleneck and a *cross-context coupling* bottleneck, and derive the optimal student under both forward and reverse KL ([Cross-context coupling](#framework));
3. show that this framework predicts the quiz result, quantitatively ([Experiments](#experiments)).


## The folklore: mode-seeking and mode-covering KL divergences {#folklore}

If $$q$$ is a student model we are training and $$p$$ is the ground-truth distribution we are trying to learn, the *reverse KL divergence* is

$$
D_{\mathrm{KL}}(q \,\Vert\, p) = \mathbb{E}_{x \sim q}\!\left[\log \frac{q(x)}{p(x)}\right],
$$

and the *forward KL divergence* is

$$
D_{\mathrm{KL}}(p \,\Vert\, q) = \mathbb{E}_{x \sim p}\!\left[\log \frac{p(x)}{q(x)}\right].
$$

The folklore that the former is "mode-seeking" and the latter "mode-covering" stems from older work in variational inference, most notably (<a href="#ref-minka2005divergence">Minka, 2005</a>; <a href="#ref-bishop2006prml">Bishop, 2006</a>), and to a lesser extent (<a href="#ref-huszar2015how">Huszár, 2015</a>; <a href="#ref-mackay2003itila">MacKay, 2003</a>; <a href="#ref-goodfellow2016nips">Goodfellow, 2017</a>; <a href="#ref-blei2017variational">Blei et al., 2017</a>).

> These divergences are zero-forcing because $$p(x) = 0$$ forces $$q(x) = 0$$. In other words, they avoid "false positives"… Zero-forcing emphasizes modeling the tails, rather than the bulk of the distribution, which tends to underestimate the variance of $$p$$.
>
> <footer>— <a href="#ref-minka2005divergence">Minka (2005)</a>, <em>Divergence Measures and Message Passing</em></footer>
{:.kl-quote}

> …a variational treatment based on the minimization of $$\mathrm{KL}(q \,\Vert\, p)$$ will tend to find one of these modes. By contrast, if we were to minimize $$\mathrm{KL}(p \,\Vert\, q)$$, the resulting approximations would average across all of the modes and … would lead to poor predictive distributions.
>
> <footer>— <a href="#ref-bishop2006prml">Bishop (2006)</a>, <em>Pattern Recognition and Machine Learning</em></footer>
{:.kl-quote}

The intuition is usually conveyed with a picture like one of these:

<div class="kl-grid">
<figure>
  <img src="/assets/img/blog/reverse-kl-is-not-mode-seeking/fig_minillm_3peak.svg" alt="A three-peaked 1-D distribution fit with a single Gaussian under forward and reverse KL">
  <figcaption>A multimodal 1-D distribution is fit with a single Gaussian. The forward-KL fit is <em>mode-covering</em> and covers all three peaks; the reverse-KL fit is <em>mode-seeking</em> and locks onto the dominant right-hand mode. Similar figures appear in (<a href="#ref-bishop2006prml">Bishop, 2006</a>; <a href="#ref-agarwal2024gkd">Agarwal et al., 2024</a>; <a href="#ref-wen2023fdistill">Wen et al., 2023</a>; <a href="#ref-wang2024beyond">Wang et al., 2024</a>).</figcaption>
</figure>
<figure>
  <img src="/assets/img/blog/reverse-kl-is-not-mode-seeking/fig_bishop_3panel.svg" alt="A bimodal 2-D distribution fit with a single Gaussian under forward and reverse KL">
  <figcaption>A bimodal 2-D distribution is fit with a single Gaussian. <strong>Left:</strong> the forward-KL fit covers both modes. <strong>Middle, right:</strong> two distinct local minima of reverse KL, one per mode. Similar figures appear in (<a href="#ref-bishop2006prml">Bishop, 2006</a>; <a href="#ref-huszar2015how">Huszár, 2015</a>).</figcaption>
</figure>
</div>

Both pictures rest on the same, highly oversimplified model: an *unconditional* distribution $$p(x)$$ is fit with a model $$q(x)$$ that is capacity-limited with respect to $$p(x)$$. This is not realistic for language models, for two reasons.

1. **Language models are conditional.** They fit a distribution $$p(v \mid c)$$ over next tokens $$v$$ with a model $$q(v \mid c)$$, where both distributions are conditioned on a context $$c$$.
2. **The expressivity bottleneck is not in the output space.** The output space is discrete, of dimension $$V$$, and language models almost always have a learnable embedding for each token in their vocabulary. For any single context $$c$$, the model $$q(v \mid c)$$ can therefore fit $$p(v \mid c)$$ to arbitrary precision. There is no under-capacity Gaussian anywhere in the picture.

The folklore is *technically* correct if one views the language model as modelling an unconditional distribution $$p(x)$$ over entire *sequences*, and trains it with a sequence-level KL divergence. That is a different objective from the token-level KL: changing the student at token $$t$$ changes the probability of the whole sequence, and hence the gradient at every token $$s > t$$. However, the vast majority of academic language-model papers, as well as every industry technical report we checked, train with token-level KL divergences.
{:.note title="Disclaimer"}


## Cross-context coupling as an alternative framework {#framework}

**The real expressivity bottleneck in LLMs is that all context-conditioned distributions are produced by the same finite model.** If two contexts receive indistinguishable internal representations, their output distributions cannot be chosen independently. We call this shared-representation constraint *cross-context coupling*.

**An effective context-information bottleneck.** To describe this constraint without tying it to a particular model component, we let $$Z$$ represent whatever information about the context the model can use when choosing its output distribution. Contexts that map to the same $$Z$$ are effectively indistinguishable and must share the same prediction $$q(v \mid z)$$. This abstraction does not specify *why* the model fails to distinguish them: the cause could be its architecture, limited capacity, parameter sharing, or incomplete optimization.

The resulting dependency structure is

$$
V \leftarrow C \rightarrow Z \rightarrow \hat V,
$$

where $$C \sim \mathcal{D}$$ is the context, $$V \sim p(v \mid C)$$ is the target token, $$Z \sim p(z \mid C)$$ is the information available to the model, and $$\hat V \sim q(v \mid Z)$$ is its prediction. To isolate the effect of this bottleneck, we take the model's pattern of context distinguishability as fixed and allow $$q(v \mid z)$$ to be any categorical distribution.

**Forward KL yields an arithmetic mixture.** The expected forward-KL objective decomposes as

$$
\begin{aligned}
\mathcal{L}_{\mathrm{FKL}}
&= \mathbb{E}_{c \sim \mathcal{D}}\, \mathbb{E}_{z \sim p(z \mid c)} \big[ D_{\mathrm{KL}}\big( p(v \mid c) \,\Vert\, q(v \mid z) \big) \big] \\
&= \mathbb{E}_{c,z} \big[ D_{\mathrm{KL}}\big( p(v \mid c) \,\Vert\, p(v \mid z) \big) \big]
 + \mathbb{E}_{c,z}\, \mathbb{E}_{v \sim p(v \mid c)} \left[ \log \frac{p(v \mid z)}{q(v \mid z)} \right] \\
&= I(V; C \mid Z)
 + \mathbb{E}_{z \sim p(z)}\, \mathbb{E}_{v \sim p(v \mid z)} \left[ \log \frac{p(v \mid z)}{q(v \mid z)} \right] \\
&= I(V; C \mid Z)
 + \mathbb{E}_{z \sim p(z)} \big[ D_{\mathrm{KL}}\big( p(v \mid z) \,\Vert\, q(v \mid z) \big) \big].
\end{aligned}
$$

The first term, $$I(V; C \mid Z)$$, is the irreducible cost of discarding context information in $$Z$$; it does not depend on the decoder. The second is minimized by

$$
q^*_{\mathrm{FKL}}(v \mid z) = p(v \mid z) = \mathbb{E}_{c \sim p(c \mid z)} \big[ p(v \mid c) \big]. \tag{1}
$$

Thus, when forward KL must use one prediction for contexts that are indistinguishable at $$z$$, it chooses their *arithmetic mixture*.

**Reverse KL yields a geometric mixture.** Reverse KL combines the same context-conditioned targets differently. Define their normalized geometric mixture as

$$
\tilde p(v \mid z) = \frac{1}{A(z)} \exp\!\Big( \mathbb{E}_{c \sim p(c \mid z)} \big[ \log p(v \mid c) \big] \Big),
\qquad
A(z) = \sum_v \exp\!\Big( \mathbb{E}_{c \sim p(c \mid z)} \big[ \log p(v \mid c) \big] \Big).
$$

The expected reverse-KL objective then becomes

$$
\begin{aligned}
\mathcal{L}_{\mathrm{RKL}}
&= \mathbb{E}_{c \sim \mathcal{D}}\, \mathbb{E}_{z \sim p(z \mid c)} \big[ D_{\mathrm{KL}}\big( q(v \mid z) \,\Vert\, p(v \mid c) \big) \big] \\
&= \mathbb{E}_{c,z} \big[ D_{\mathrm{KL}}\big( q(v \mid z) \,\Vert\, \tilde p(v \mid z) \big) \big]
 + \mathbb{E}_{c,z}\, \mathbb{E}_{v \sim q(v \mid z)} \left[ \log \frac{\tilde p(v \mid z)}{p(v \mid c)} \right] \\
&= \mathbb{E}_{z \sim p(z)} \big[ D_{\mathrm{KL}}\big( q(v \mid z) \,\Vert\, \tilde p(v \mid z) \big) \big]
 + \mathbb{E}_{z \sim p(z)}\, \mathbb{E}_{v \sim q(v \mid z)} \Big[ \log \tilde p(v \mid z) - \mathbb{E}_{c \sim p(c \mid z)} \big[ \log p(v \mid c) \big] \Big] \\
&= \mathbb{E}_{z \sim p(z)} \big[ D_{\mathrm{KL}}\big( q(v \mid z) \,\Vert\, \tilde p(v \mid z) \big) \big]
 + \mathbb{E}_{z \sim p(z)}\, \mathbb{E}_{v \sim q(v \mid z)} \big[ -\log A(z) \big] \\
&= \mathbb{E}_{z \sim p(z)} \big[ D_{\mathrm{KL}}\big( q(v \mid z) \,\Vert\, \tilde p(v \mid z) \big) \big]
 + \mathbb{E}_{z \sim p(z)} \big[ -\log A(z) \big].
\end{aligned}
$$

Again, the second term is fixed by the bottleneck, so the optimum is

$$
q^*_{\mathrm{RKL}}(v \mid z) = \tilde p(v \mid z) = \frac{1}{A(z)} \exp\!\Big( \mathbb{E}_{c \sim p(c \mid z)} \big[ \log p(v \mid c) \big] \Big). \tag{2}
$$

The distinction is clearest in the fully context-confused limit. If $$Z$$ is independent of $$C$$, the model must use one output distribution for every context. Forward KL averages *probabilities*: a token retains the mass it receives on average across contexts. Reverse KL averages *log-probabilities*: a token is suppressed when it is assigned very low probability in the other contexts sharing the representation. Its optimum therefore favors tokens with broad cross-context support.

**Corollary: cross-context compromise latching.** This produces a failure mode that the unconditional mode-seeking picture does not predict. Under a reverse-KL objective, a desired token in a context $$c$$ may be disproportionately weighted down if it is highly unlikely in other contexts. Conversely, tokens that are merely *acceptable* in many contexts may be disproportionately upweighted, even if they are not a mode of any individual $$p(v \mid c)$$. We term this behavior *cross-context compromise latching*. The experiment below tests this prediction directly.

We further hypothesize that this phenomenon makes models trained with reverse KL predict more "filler" tokens than models trained with forward KL.


## Experiments {#experiments}

### Experiment 1: compromise latching in a toy setting

To investigate to what extent the compromise-latching pathology occurs in realistic settings, we set up a tractable experiment in a knowledge-distillation setting. This is the setting of the [quiz](#quiz); here are the details.

**Experimental setup.** We create a synthetic database of $$N = 10{,}000$$ book → author associations and attempt to distill it from an open-book teacher into a closed-book student. The student must therefore internalize all 10,000 associations. The teacher is a frozen `Qwen2.5-3B-Instruct` (<a href="#ref-qwen2024qwen25">Qwen Team, 2024</a>) that sees a 10-pair list containing the queried book and is instructed to answer with its author, or `unknown` if the book is not in the list; two natural sentences in the prompt (a warning that the list may contain transcription errors, and a demonstration of answering `unknown`) make the teacher hedge visibly without any artificial modification of its output distribution. The student is the base model `Qwen2.5-3B`, trained on the closed-book prompt `By whom was <book> written?` using a KL divergence objective. We compare exact full-vocabulary forward-KL and reverse-KL distillation on the answer tokens against an SFT baseline trained on the ground-truth answers, under a fixed budget of 10 epochs. Hyperparameters are tuned per method on a held-out seed, selecting the best validation NLL among checkpoints whose MMLU (<a href="#ref-hendrycks2021mmlu">Hendrycks et al., 2021</a>) stays within 1.5 points of the untrained baseline, which forbids configurations that buy task NLL by destroying general capability. We report mean ± std over 5 seeds, evaluating after every epoch on 1,000 held-out pairs under an intentionally paraphrased prompt (`The author of <book> is`).

**Teacher characterization.** The [table above](#quiz) summarizes the teacher's behavior over the training prompts of the five evaluation seeds. The teacher is a near-oracle for the task, with a median P(correct author) of 0.99997, and a small, heavy-tailed hedge: `unknown` receives 0.69% of the mass on average, but only $$1.4 \times 10^{-6}$$ in the median context.

**The framework predicts compromise latching.** In the (unrealistic) fully context-confused limit, the [framework](#framework) predicts that the forward-KL-optimal student outputs the *arithmetic* mixture of the teacher's per-context first-token distributions. This mixture assigns `unknown` its average mass of **0.74%**.[^tuning-seed] The reverse-KL-optimal student outputs the *normalized geometric* mixture, which on the same logits assigns **99.2%** of its mass to `unknown` tokens. The reason is that `unknown` is the only token with non-negligible probability under *every* context. The framework therefore predicts that, to the extent the student conflates contexts, reverse-KL training should collapse the student onto `unknown`, even though the teacher grants it less than 1% mass in each context.

<div class="kl-grid">
<figure>
  <img src="/assets/img/blog/reverse-kl-is-not-mode-seeking/val_nll_e3.png" alt="Validation NLL of the correct author">
  <figcaption>Validation NLL of the correct answers under the paraphrased prompt (mean ± std over 5 seeds).</figcaption>
</figure>
<figure>
  <img src="/assets/img/blog/reverse-kl-is-not-mode-seeking/val_p1_unknown_e3.png" alt="Mean first-token probability of unknown">
  <figcaption>Mean first-token probability of <code>unknown</code> under the validation prompt. The teacher's own arithmetic mean is 0.69%.</figcaption>
</figure>
</div>

**Results.** *Reverse KL never learns the mapping*, while forward KL does. MMLU is untouched for reverse KL and stays within the base ± 1.5 bounds for forward KL. For reverse KL, the first-token probability of `unknown` climbs monotonically to 0.3–0.45, amplifying the teacher's 0.7% hedge (arithmetic mean) by ~50×: a collapse toward the geometric-mixture optimum. One step up the tuned learning-rate grid ($$3 \times 10^{-6}$$), the collapse is near-total within a single epoch (P(`unknown`) = 0.998), in quantitative agreement with the 99.2% prediction above. Forward KL, by contrast, is faithful: its P(`unknown`) settles at 1–2%, close to the teacher's own hedge. This is cross-context compromise latching exactly as predicted: reverse KL latches onto the one token that is "not-so-bad" in every context, a hedge the teacher produces through natural prompting alone, and it does so *instead of*, not in addition to, learning the 10,000 desired associations.

### Experiment 1b: the same setting without the hedging prompt

<div class="kl-grid">
<figure>
  <img src="/assets/img/blog/reverse-kl-is-not-mode-seeking/val_nll_e4.png" alt="Validation NLL of the correct author, teacher prompted without hedging sentences">
  <figcaption>Validation NLL of the correct answers under the paraphrased prompt (mean ± std over 5 seeds), distilling from the teacher prompted <em>without</em> the two hedging sentences.</figcaption>
</figure>
<figure>
  <img src="/assets/img/blog/reverse-kl-is-not-mode-seeking/val_p1_unknown_e4.png" alt="Mean first-token probability of unknown, teacher prompted without hedging sentences">
  <figcaption>Mean first-token probability of <code>unknown</code> under the validation prompt, same setting. The teacher's own arithmetic mean is 0.03%.</figcaption>
</figure>
</div>

Removing the two hedging sentences lowers the teacher's average `unknown` mass from 0.69% to 0.03%. SFT and forward KL behave as before. Reverse KL still fails to learn the mapping, with a validation NLL that plateaus around 5–6 nats and drifts upward, but it no longer latches onto `unknown`: all three students keep P(`unknown`) at or below roughly 0.1%.

<!-- TODO(jonas): interpret Experiment 1b. Without the hedge token, what does the reverse-KL student collapse onto instead? -->


## Conclusion

Reverse KL is routinely described as *mode-seeking* and forward KL as *mode-covering*. That picture is inherited from variational inference and the textbook exercise of approximating a fixed, multimodal *unconditional* distribution with a deliberately under-capacity family. In this post, we argued that this analogy is misleading for the token-level objectives used in modern language-model distillation and KL-regularized RL.

The binding constraint is not output-space capacity but *cross-context coupling*: the requirement that a single finite model assign one prediction to every context that shares the same internal representation. Reframing the problem around that bottleneck yields a sharper distinction than mode-seeking versus mode-covering. When contexts are pooled at $$Z$$, forward-KL distillation targets the *arithmetic* mixture of the teacher conditionals; reverse-KL distillation targets their *normalized geometric* mixture. In the limit where the student treats all contexts alike, geometric pooling elevates tokens that are merely acceptable in many contexts. We call the resulting failure mode *cross-context compromise latching*: the student latches onto a cross-context compromise that need not be a mode of any single $$p(v \mid c)$$, and this may outright prevent it from learning context-specific structure.

Our book–author distillation experiment makes this concrete. A near-oracle open-book teacher assigns less than 1% first-token mass to `unknown` on average, yet a closed-book student trained with reverse KL learns to predict `unknown` all the time, while failing to internalize the 10,000 associations. Forward KL tracks the teacher's hedge and learns the mapping.

We do not claim that reverse KL is never useful. We do claim that invoking mode-seeking as the default intuition for token-level reverse KL in on-policy distillation and RL obscures the mechanism that matters in practice. A corrected folklore is not "reverse KL seeks modes," but **"reverse KL geometrically pools teacher conditionals over whatever contexts the student confuses."**


[^opd]: (<a href="#ref-gu2024minillm">Gu et al., 2024</a>; <a href="#ref-agarwal2024gkd">Agarwal et al., 2024</a>; <a href="#ref-wen2023fdistill">Wen et al., 2023</a>; <a href="#ref-ko2024distillm">Ko et al., 2024</a>; <a href="#ref-ko2025distillm2">Ko et al., 2025</a>; <a href="#ref-sessa2024bond">Sessa et al., 2024</a>; <a href="#ref-lu2025onpolicydistillation">Lu & Thinking Machines Lab, 2025</a>; <a href="#ref-xu2025skd">Xu et al., 2025</a>; <a href="#ref-jin2026entropy">Jin et al., 2026</a>; <a href="#ref-song2026survey">Song et al., 2026</a>; <a href="#ref-nvidia2026nemotron3ultra">NVIDIA, 2026</a>; <a href="#ref-nvidia2026nemotroncascade2">NVIDIA, 2026</a>; <a href="#ref-deepseek2026v4">DeepSeek-AI, 2026</a>; <a href="#ref-kimi2026k3">Kimi Team, 2026</a>; <a href="#ref-glm2026glm5">GLM Team, 2026</a>)
[^rl]: (<a href="#ref-ziegler2019finetuning">Ziegler et al., 2019</a>; <a href="#ref-stiennon2020learning">Stiennon et al., 2020</a>; <a href="#ref-ouyang2022training">Ouyang et al., 2022</a>; <a href="#ref-bai2022training">Bai et al., 2022</a>; <a href="#ref-korbak2022rl">Korbak et al., 2022</a>; <a href="#ref-rafailov2023direct">Rafailov et al., 2023</a>; <a href="#ref-wang2024beyond">Wang et al., 2024</a>; <a href="#ref-shao2024deepseekmath">Shao et al., 2024</a>; <a href="#ref-apple2024afm">Apple, 2024</a>; <a href="#ref-lambert2024tulu3">Lambert et al., 2024</a>; <a href="#ref-olmo2025olmo2">OLMo Team, 2025</a>; <a href="#ref-deepseek2025v32">DeepSeek-AI, 2025</a>)
[^tuning-seed]: Computed on the held-out tuning seed, hence 0.74% rather than the 0.69% pooled over the evaluation seeds.

## References

<ul class="kl-refs">
  <li id="ref-agarwal2024gkd">Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos, Matthieu Geist, and Olivier Bachem (2024). On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes. <em>International Conference on Learning Representations</em>. <a href="https://arxiv.org/abs/2306.13649">arXiv:2306.13649</a></li>
  <li id="ref-apple2024afm">Apple (2024). Apple Intelligence Foundation Language Models. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/2407.21075">arXiv:2407.21075</a></li>
  <li id="ref-bai2022training">Yuntao Bai, Andy Jones, Kamal Ndousse, Amanda Askell, Anna Chen, Nova DasSarma, et al. (2022). Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/2204.05862">arXiv:2204.05862</a></li>
  <li id="ref-bishop2006prml">Christopher M. Bishop (2006). Pattern Recognition and Machine Learning. <em>Springer</em>.</li>
  <li id="ref-blei2017variational">David M. Blei, Alp Kucukelbir, and Jon D. McAuliffe (2017). Variational Inference: A Review for Statisticians. <em>Journal of the American Statistical Association</em> 112(518), 859–877. <a href="https://arxiv.org/abs/1601.00670">arXiv:1601.00670</a></li>
  <li id="ref-deepseek2025v32">DeepSeek-AI (2025). DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/2512.02556">arXiv:2512.02556</a></li>
  <li id="ref-deepseek2026v4">DeepSeek-AI (2026). DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/2606.19348">arXiv:2606.19348</a></li>
  <li id="ref-glm2026glm5">GLM Team (2026). GLM-5: From Vibe Coding to Agentic Engineering. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/2602.15763">arXiv:2602.15763</a></li>
  <li id="ref-goodfellow2016nips">Ian Goodfellow (2017). NIPS 2016 Tutorial: Generative Adversarial Networks. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/1701.00160">arXiv:1701.00160</a></li>
  <li id="ref-gu2024minillm">Yuxian Gu, Li Dong, Furu Wei, and Minlie Huang (2024). MiniLLM: Knowledge Distillation of Large Language Models. <em>International Conference on Learning Representations</em>. <a href="https://arxiv.org/abs/2306.08543">arXiv:2306.08543</a></li>
  <li id="ref-hendrycks2021mmlu">Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt (2021). Measuring Massive Multitask Language Understanding. <em>International Conference on Learning Representations</em>.</li>
  <li id="ref-huszar2015how">Ferenc Huszár (2015). How (not) to Train your Generative Model: Scheduled Sampling, Likelihood, Adversary?. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/1511.05101">arXiv:1511.05101</a></li>
  <li id="ref-jin2026entropy">Woogyeol Jin, Taywon Min, Yongjin Yang, et al. (2026). Entropy-Aware On-Policy Distillation of Language Models. <em>International Conference on Machine Learning</em>. <a href="https://arxiv.org/abs/2603.07079">arXiv:2603.07079</a></li>
  <li id="ref-kimi2026k3">Kimi Team (2026). Kimi K3: Open Frontier Intelligence. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/2607.24653">arXiv:2607.24653</a></li>
  <li id="ref-ko2024distillm">Jongwoo Ko, Sungnyun Kim, Tianyi Chen, and Se-Young Yun (2024). DistiLLM: Towards Streamlined Distillation for Large Language Models. <em>International Conference on Machine Learning</em>. <a href="https://arxiv.org/abs/2402.03898">arXiv:2402.03898</a></li>
  <li id="ref-ko2025distillm2">Jongwoo Ko, Tianyi Chen, Sungnyun Kim, Tianyu Ding, Luming Liang, Ilya Zharkov, and Se-Young Yun (2025). DistiLLM-2: A Contrastive Approach Boosts the Distillation of LLMs. <em>International Conference on Machine Learning</em>. <a href="https://arxiv.org/abs/2503.07067">arXiv:2503.07067</a></li>
  <li id="ref-korbak2022rl">Tomasz Korbak, Ethan Perez, and Christopher L. Buckley (2022). RL with KL Penalties is Better Viewed as Bayesian Inference. <em>Findings of the Association for Computational Linguistics: EMNLP 2022</em>. <a href="https://arxiv.org/abs/2205.11275">arXiv:2205.11275</a></li>
  <li id="ref-lambert2024tulu3">Nathan Lambert, Jacob Morrison, Valentina Pyatkin, et al. (2024). Tülu 3: Pushing Frontiers in Open Language Model Post-Training. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/2411.15124">arXiv:2411.15124</a></li>
  <li id="ref-lu2025onpolicydistillation">Kevin Lu and Thinking Machines Lab (2025). On-Policy Distillation. <em>Thinking Machines Lab: Connectionism</em>. <a href="https://thinkingmachines.ai/blog/on-policy-distillation/">link</a></li>
  <li id="ref-mackay2003itila">David J. C. MacKay (2003). Information Theory, Inference, and Learning Algorithms. <em>Cambridge University Press</em>.</li>
  <li id="ref-minka2005divergence">Thomas Minka (2005). Divergence Measures and Message Passing. <em>Microsoft Research</em> MSR-TR-2005-173.</li>
  <li id="ref-nvidia2026nemotron3ultra">NVIDIA (2026). Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/2606.15007">arXiv:2606.15007</a></li>
  <li id="ref-nvidia2026nemotroncascade2">NVIDIA (2026). Nemotron-Cascade 2: Post-Training LLMs with Cascade RL and Multi-Domain On-Policy Distillation. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/2603.19220">arXiv:2603.19220</a></li>
  <li id="ref-olmo2025olmo2">OLMo Team (2025). 2 OLMo 2 Furious. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/2501.00656">arXiv:2501.00656</a></li>
  <li id="ref-ouyang2022training">Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, et al. (2022). Training Language Models to Follow Instructions with Human Feedback. <em>Advances in Neural Information Processing Systems</em>. <a href="https://arxiv.org/abs/2203.02155">arXiv:2203.02155</a></li>
  <li id="ref-qwen2024qwen25">Qwen Team (2024). Qwen2.5 Technical Report. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/2412.15115">arXiv:2412.15115</a></li>
  <li id="ref-rafailov2023direct">Rafael Rafailov, Archit Sharma, Eric Mitchell, Christopher D. Manning, Stefano Ermon, and Chelsea Finn (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model. <em>Advances in Neural Information Processing Systems</em>. <a href="https://arxiv.org/abs/2305.18290">arXiv:2305.18290</a></li>
  <li id="ref-sessa2024bond">Pier Giuseppe Sessa, Robert Dadashi, Léonard Hussenot, Johan Ferret, Nino Vieillard, Alexandre Ramé, et al. (2024). BOND: Aligning LLMs with Best-of-N Distillation. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/2407.14622">arXiv:2407.14622</a></li>
  <li id="ref-shao2024deepseekmath">Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/2402.03300">arXiv:2402.03300</a></li>
  <li id="ref-song2026survey">Mingyang Song, Mao Zheng, et al. (2026). A Survey of On-Policy Distillation for Large Language Models. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/2604.00626">arXiv:2604.00626</a></li>
  <li id="ref-stiennon2020learning">Nisan Stiennon, Long Ouyang, Jeff Wu, Daniel M. Ziegler, Ryan Lowe, Chelsea Voss, Alec Radford, Dario Amodei, and Paul Christiano (2020). Learning to Summarize from Human Feedback. <em>Advances in Neural Information Processing Systems</em>. <a href="https://arxiv.org/abs/2009.01325">arXiv:2009.01325</a></li>
  <li id="ref-wang2024beyond">Chaoqi Wang, Yibo Jiang, Chenghao Yang, Han Liu, and Yuxin Chen (2024). Beyond Reverse KL: Generalizing Direct Preference Optimization with Diverse Divergence Constraints. <em>International Conference on Learning Representations</em>. <a href="https://arxiv.org/abs/2309.16240">arXiv:2309.16240</a></li>
  <li id="ref-wen2023fdistill">Yuqiao Wen, Zichao Li, Wenyu Du, and Lili Mou (2023). f-Divergence Minimization for Sequence-Level Knowledge Distillation. <em>Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics</em>. <a href="https://arxiv.org/abs/2307.15190">arXiv:2307.15190</a></li>
  <li id="ref-xu2025skd">Wenda Xu, Rujun Han, Zifeng Wang, Long T. Le, Dhruv Madeka, Lei Li, William Yang Wang, Rishabh Agarwal, Chen-Yu Lee, and Tomas Pfister (2025). Speculative Knowledge Distillation: Bridging the Teacher-Student Gap Through Interleaved Sampling. <em>International Conference on Learning Representations</em>. <a href="https://arxiv.org/abs/2410.11325">arXiv:2410.11325</a></li>
  <li id="ref-ziegler2019finetuning">Daniel M. Ziegler, Nisan Stiennon, Jeffrey Wu, Tom B. Brown, Alec Radford, Dario Amodei, Paul Christiano, and Geoffrey Irving (2019). Fine-Tuning Language Models from Human Preferences. <em>arXiv preprint</em>. <a href="https://arxiv.org/abs/1909.08593">arXiv:1909.08593</a></li>
</ul>
