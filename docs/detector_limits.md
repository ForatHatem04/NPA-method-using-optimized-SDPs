# How bad may a detector be? Exact limits for two qubits

Alice's detector is perfect, Bob's clicks with probability $\eta$, independently of everything else. All events count; there is no
fair-sampling assumption. Every statement below comes with a program that checks its finite part in exact arithmetic and needs only
the Python standard library:

```bash
python proofs/verify_trees.py            # Theorem 1
python proofs/verify_triangle.py         # Theorem 2
python proofs/verify_floor.py            # Theorems 3 and 4
python proofs/verify_fixed_settings.py   # three concrete experiments
python proofs/verify_columns.py          # larger dimension
```

| | Statement | Settings |
|---|---|---|
| Theorem 1 | Every *tree inequality* (I3322 and I_NN22 are among them) is violated by two qubits if and only if $\eta>3/7$ | any number |
| Theorem 2 | The same limit for the facet I4322^2, which is not a tree | 4 and 3 |
| Theorem 3 | If Alice's reduced Bloch vector has length $r\le1-1/\sqrt2$, **no** Bell inequality is violated at $\eta\le3/7$ | any number |
| Theorem 4 | In the limit of weak entanglement in which Theorem 1 reaches $3/7$, **no** Bell inequality is violated at $\eta\le2/5$ | any finite number |
| Conjecture | $3/7$ is the limit for every two-qubit state and every Bell inequality with two outcomes for Alice | open |

"Two qubits" always means states of Schmidt number at most two in any dimension, mixed or not, with any two-outcome measurements of
Alice and shared randomness.

## 1. Tree inequalities

Take a rooted binary tree with $N$ leaves. Leaf $i$ is a setting of Bob, with flag $B_i$ = "his first outcome clicked". Alice has an
anchor $A$ and one test $A_v$ for every inner node $v$, which answers *left* ($A_v=1$) or *right*. The inequality is

$$J=\sum_iP(AB_i)-\sum_ve_v\ \le\ \frac{P(A)}\eta ,\qquad e_v=\sum_{i\text{ left of }v}P(\bar A_vB_i)+\sum_{i\text{ right of }v}P(A_vB_i).\tag{1}$$

Here the probabilities are those of ideal detectors; on observed data multiply by $\eta$. The caterpillar tree is $I_{NN22}$, with $I_{3322}$ for $N=3$, and the balanced tree with four leaves is $I^3_{4422}$ of Brunner and Gisin.

*Local bound.* On observed data the inequality reads $J\le P(A)$. Let $k$ flags be on. If $A=0$ then $J\le0$. If $A=1$, exactly $k-1$ inner nodes
have a flag on both sides (for $k\ge1$), and whatever $A_v$ answers, such a node costs at least one. So $J\le k-(k-1)=1$. For $N\le8$ the
checker confirms that all 46 shapes with $N\ge3$ are facets (`--leaves 8`).

**Theorem 1.** *For every tree with $N\ge3$ leaves, two qubits violate (1) if and only if $\eta>3/7$.*

### Reduction to rays

Both sides are affine in the state and in each effect, so take a pure state and projections $A$, $A_v$. A Schmidt rank of at most two puts Alice
on $\mathbb C^2$ with reduced state $\rho$, and Bob's flag $i$ leaves her with $G_i$, $0\le G_i\le\rho$, where $P(XB_i)=\operatorname{tr}XG_i$. Leaf $i$ is charged
the operator $Q_i=\sum_v(1-A_v\text{ or }A_v)$ over the nodes above it, and $J=\sum_i\operatorname{tr}(A-Q_i)G_i$.

- $A=0$: $J\le0$.
- $A=uu^*$, $p=u^*\rho u$. If $G_iu=0$ its term is at most $0$. Otherwise replace $G_i$ by $G_iuu^*G_i/(u^*G_iu)\le G_i$; this keeps $\operatorname{tr}AG_i$ and does not increase
  $\operatorname{tr}Q_iG_i$. In a basis that ends in $u$ it is $\alpha_ip\,w_iw_i^*$ with $w_i=(z_i,1)$ and $0\le\alpha_i\le1$. Hence
  $$J\le p\sum_i\max(0,\,1-w_i^*Q_iw_i).\tag{2}$$
- $A=1$. With $P$ the test at the root, the left part of the tree sees $1-(1-P)=P$ as its anchor and the right part sees $1-P$. If $P$ has rank one, the previous case gives
  $J\le\frac73\operatorname{tr}P\rho+\frac73\operatorname{tr}(1-P)\rho=\frac73$. If $P\in\{0,1\}$ one part has anchor $0$ and the other is a smaller tree with anchor $1$; a single leaf has $J\le1$.

So it remains to bound the sum in (2) by $7/3$ for all trees, tests and columns.

### One function for all subtrees

For $Q=\begin{pmatrix}A&B\\\bar B&C\end{pmatrix}\ge0$ put $D=|B|^2/A$, $c=C-D$ ($D=0$ if $A=0$) and

$$\ell(Q)=1-c,\qquad \pi(Q)=1+\frac1{1+2A}-2c-\frac D{1+A},\qquad\Psi=\max(0,\ell,\pi).$$

**(a) $\ell$ is the best leaf.** $\ell(Q)=\sup_z[1-(z,1)Q(z,1)^*]$, by completing the square.

**(b) $\pi$ bounds the best pair.** For two columns with mean $M$, half difference $V$, $m=|M|$, $v=|V|$, the difference of $w_1w_1^*$ and $w_2w_2^*$ has trace $4\operatorname{Re}M\bar V$ and determinant
$-4v^2$. So no test tells them apart with an error below $1+m^2+v^2-2v\sqrt{1+m^2}$. Under a further charge $Q$ the two leaves are worth at most

$$1-m^2-v^2+2v\sqrt{1+m^2}-2(Am^2-2|B|m+C)-2Av^2\ \le\ \pi(Q),$$

after maximizing over $v$ and then $m$, where $\pi(Q)$ is the exact maximum.

Both functions are suprema of functions $\text{const}-\operatorname{tr}QX$ with $X\ge0$, so $\ell$, $\pi$ and $\Psi$ do not increase when $Q$ grows.

**(c) One step.** *If $\operatorname{tr}Q\ge1$ and $P$ is a projection, then $\Psi(Q+P)+\Psi(Q+1-P)\le\Psi(Q)$.*

- $P\in\{0,1\}$: for $Q+1$ one has $c\ge1$ and $A\ge1$, so $\Psi(Q+1)=0$. If $A=0$ then $c\ge1$ for $Q$ and both new charges, and everything is zero.
- One of the two values is zero: monotonicity.
- $\ell+\ell\le\pi(Q)$ by (b).
- $\ell(Q+P)+\pi(Q+1-P)\le\pi(Q)$ and $\pi(Q+P)+\pi(Q+1-P)\le\pi(Q)$. Write $B=A\beta$ and let $P$ be the ray $(\sqrt p,\sqrt s)$, $p+s=1$, with a phase removed. Then
  $$c(Q+P)=c+\frac{A|\sqrt p\,\beta-\sqrt s|^2}{A+p},\qquad D(Q+P)=\frac{|A\beta+\sqrt{ps}|^2}{A+p},$$
  and for $1-P$ exchange $p$ with $s$ and change the sign of $\sqrt{ps}$. The difference of the two sides is
  $$b\,|\beta|^2+x\sqrt{ps}\operatorname{Re}\beta+e+\mu(\operatorname{tr}Q-1)+(\kappa-\mu)c,\qquad\kappa\in\{1,2\},\quad \mu=\max\bigl(0,\tfrac{1-A}2\bigr),$$
  with rational functions $b,x,e$ of $A$ and $p$. It is nonnegative if $b\ge0$, $e\ge0$ and $4be\ge ps\,x^2$. That is twelve polynomial inequalities on the unit square
  (six for $A\le1$, six for $1/A\le1$); their Bernstein coefficients are nonnegative once the square is cut into at most 6 boxes.

**(d) Induction.** For $\operatorname{tr}Q\ge1$ the sum in (2) over a subtree with the extra charge $Q$ is at most $\Psi(Q)$: a leaf by (a), an inner node by (c).

**(e) The root.** There $Q=0$. A constant test charges $1$ to one side, which is then worth $0$, and leaves a smaller tree. A test of rank one charges $P$ and $1-P$. With $p=P_{11}$,

$$\Psi(P)=F(p)=1+\frac{2p^2}{(1+p)(1+2p)},\qquad \frac73-F(p)-F(1-p)=\frac{5\,p(1-p)(2p-1)^2}{3(1+p)(1+2p)(2-p)(3-2p)}\ge0 .$$

So $J\le\frac73P(A)$, and there is no violation for $1/\eta\ge7/3$.

### Above 3/7

A tree with at least three leaves has an inner node below another one. Take one leaf from each side of the lower node and one from the other side of the upper node, and set all other $B_i=0$. What is left is
$I_{3322}$. The state $|00\rangle+r^2|11\rangle$ with the rays of `verify_threshold.py` has $J/P(A)\ge\frac73-\frac{25}9r^2$. $\square$

## 2. Three events compared in pairs

$$\sum_{i=1}^3P(AB_i)-\sum_{i<j}\bigl[P(\bar A_{ij}B_i)+P(A_{ij}B_j)\bigr]\le\frac{P(A)}\eta\tag{3}$$

is the facet $I^2_{4322}$ of Brunner and Gisin. With $k$ flags on and $A=1$ the pairs cost at least $\binom k2\ge k-1$.

**Theorem 2.** *Two qubits violate (3) if and only if $\eta>3/7$.*

This does not follow from Theorem 1: three columns can cost less in pairs than in any tree. The proof follows an external work order; the certificate is our own.

*Reduction.* Fix the other measurements; the best $A$ projects on the nonnegative part of $\sum G_i-\frac73\rho$. If that is $1$, then $G_i\ge\frac73\rho-2\rho=\frac13\rho$, each error is at least $\frac13$ and $J\le2$. If it has
rank one, $G_i$ may be replaced by $\alpha_ip\,w_iw_i^*$ as before, which does not increase the errors. Then $J/p$ is convex in the weights $\alpha_i$, because errors are concave, so weights $0$ and $1$ suffice; two columns give at most $2$. Three columns $w_i$ remain, and the three
errors must exceed $\frac23$. The best test of a pair has rank one. Name the tests so that column $i$ pays $K_i=1+P_j-P_k$, $(i,j,k)$ cyclic, and let $n_i=(X_i,Y_i,Z_i)$ be the Bloch vector of $P_i$. Put $a_i=1+\frac12(Z_j-Z_k)$; these add up to $3$. If $a_i=0$, column $i$ pays $2$.
Otherwise the least $w_i^*K_iw_i$ is $\det K_i/a_i=(1+n_j\cdot n_k)/(2a_i)$, and

$$\sum_i\frac{1+n_j\cdot n_k}{2a_i}>\frac23\iff|M|^2>D_0:=2\sum a_i^2-9+\tfrac83a_1a_2a_3,\qquad M=\sum a_in_i .$$

Sort $a\le b\le c=1+s$ (an odd permutation changes the sign of all $n_i$) and put $l=2s-1$. Then $D_0=l^2+\frac43l\,ab$.

1. $s<\frac12$: $b\le c$ gives $ab\ge(1-2s)(1+s)$, hence $D_0<0$.
2. $s=\frac12$: $D_0=0$, and $M=0$ would need $n_1=n_2$, against $Z_1-Z_2=2s$.
3. $s>\frac12$: $|n_1-n_2|\ge2s$ gives $|an_1+bn_2|^2\le X=(a+b)^2-4abs^2$ and $|M|\ge c-\sqrt X>0$. With $T=c^2+X-D_0=2c(2-s)-4ab(s^2+\frac l3)>0$,
   $$T^2-4c^2X=\tfrac{16}9abc^2\bigl[ab(3s-1)^2+3(3s-2)l\bigr].$$
   A positive bracket gives $(c-\sqrt X)^2>D_0$. What is left is $0<l<\frac13$ and $ab(1+3l)^2\le6l(1-3l)$. There $ab\le\frac14$, $a<\frac14$ and $1<b<\frac32$.
4. In the region left write $Z_2=-1+2u$, $Z_1=l+2u$, $Z_3=1+2u-2a$, $0\le u\le a$. Then $M_z=l+6u-2a$. If $u\ge\frac a2$, $M_z\ge l+a>\sqrt{D_0}$. Otherwise let $q=1-2u/a\in(0,1]$ and
   $$C=c^2(1+q)(2-a(1+q)),\quad B=b^2(1-q)(2-a(1-q)),\quad H=l\bigl(6q-\tfrac{2l}3-\tfrac{4a}3\bigr)-a(1-3q)^2 .$$
   $D_0-M_z^2=aH$, and the parts of $cn_3$, $bn_2$, $an_1$ across the axis have lengths $\sqrt{aC}$, $\sqrt{aB}$ and at most $a$. If $H<0$ we are done. Otherwise $\sqrt C-\sqrt B>\sqrt a+\sqrt H$ suffices, and by Cauchy
   $(C-B)^2>4(C+B)(a+H)$. This is a polynomial of degree 4 in $q$; its sign is certified on 19 cells in $(l,a)$ and one wedge at $l=0$.

*Above 3/7*: the columns $(-\frac13,1)$, $(\frac13,1)$, $(M,1)$ have the value $\frac73-\frac{16}{9(1+M^2)}$; take $M$ large and then little entanglement. $\square$

## 3. All Bell inequalities at once

A Bell inequality cannot be violated by statistics that are a mixture of deterministic strategies. So these two theorems build the mixture, without naming an inequality. Alice's measurements are projective with two outcomes; other two-outcome
measurements are mixtures of these. Let $\lambda$ be a point on the unit sphere, averages are uniform, and $(\cdot)_+=\max(0,\cdot)$. Two facts: $\langle4(n\cdot\lambda)_+\rangle=1$ for a unit vector $n$, and
$\langle4(n\cdot\lambda)_+\operatorname{sign}(a\cdot\lambda)\rangle=a\cdot n$. So the density $4(n\cdot\lambda)_+$ and the answer $[a\cdot\lambda>0]$ imitate a qubit with Bloch vector $n$.

**Theorem 3.** *Let $r<1$ be the length of Alice's reduced Bloch vector $\mathbf r$. For any number of settings and any measurements of Bob, the statistics including the no-click event are local if*

$$\eta\le\frac{1-r}{I(r)-r},\qquad I(r)=1+\frac{1-r^2}r\operatorname{artanh}r .$$

*This is at least $3/7$ for $r\le1-1/\sqrt2$, that is $t\ge0.740$ for $|00\rangle+t|11\rangle$.*

*Proof.* Refine the states that Bob's outcomes leave to Alice into pure ones, with weights $p_i$ and Bloch vectors $n_i$; $\sum p_in_i=\mathbf r$ for every setting. With $v=\mathbf r\cdot\lambda$,
$\sum_ip_i|n_i\cdot\lambda|\le\bigl(\sum_ip_i(n_i\cdot\lambda)^2\bigr)^{1/2}\le E:=\sqrt{1-r^2+v^2}$, since the parts of the $n_i$ across $\lambda$ average to one of length $\sqrt{r^2-v^2}$. Let the source have the density

$$h=2\bigl[v+(1-\eta)|v|+\eta E\bigr]+1-(1-\eta)r-\eta I(r).$$

The constant is nonnegative by assumption, $\langle2E\rangle=I(r)$ and $\langle|v|\rangle=r/2$, so $\langle h\rangle=1$; the odd part of $h$ is $2v$, which gives Alice's marginals. Given $\lambda$, Bob answers $i$ with probability $4\eta p_i(n_i\cdot\lambda)_+/h$ and
otherwise does not click. These add up to $2\eta(v+\sum_ip_i|n_i\cdot\lambda|)/h\le1$. The joint probabilities of clicks are right, hence also those without. Finally $\operatorname{artanh}r\le r+\frac{r^3}{3(1-r^2)}$ gives $I\le2-\frac23r^2$, and $7(1-r)-3(2-\frac23r^2-r)=1-4r+2r^2\ge0$
for $r\le1-1/\sqrt2$. $\square$

**Theorem 4.** *Fix finitely many projections of Alice and finitely many numbers $z_y$. Let the state be $|00\rangle+t|11\rangle$ and let Bob's measurement $y$ consist of the projection on $(tz_y,1)$ and its complement. If $\eta\le2/5$, the statistics including the no-click
event are local for all sufficiently small $t$.*

For every $\eta>3/7$ a tree inequality is violated in this regime. So whatever inequality one uses there, with any number of settings, the limit lies between $0.4$ and $0.4286$.

*Proof.* Up to the norm $1+t^2$ of the state, $\rho=\operatorname{diag}(1,t^2)$, and the first outcome of measurement $y$ leaves $G_y=\frac{t^2}{N_y}w_yw_y^*$ with $w_y=(\bar z_y,1)$, $N_y=1+t^2|z_y|^2$. Let $A_0$ be the projection on $(0,1)$ (add it if needed; its complement is not a new setting).

*The sphere part.* Let $u$ be the component of $\lambda$ along the state $(0,1)$, $h(u)=\frac14(9+4u+3u^2)$, so $\langle h\rangle=\frac52$, and $s_y=w_y^*(\lambda\cdot\sigma)w_y$. By the lemma below there are densities $0\le f_y\le\min(h,4(s_y)_+)$ with $\langle f_y\rangle=1$. Because of
$f_y\le4(s_y)_+$, the answers $[a\cdot\lambda>0]$ obey
$$\langle f_y[a\cdot\lambda>0]\rangle\le w_y^*A_aw_y,\qquad\langle f_y[a\cdot\lambda<0]\rangle\le w_y^*(1-A_a)w_y .\tag{4}$$

*The source.* (i) With weight $t^2$: $A_0=1$, $\lambda$ has the density $\frac25h$, and $A_a=[a\cdot\lambda>0]$ for all other projections of Alice. Bob's outcome $y$ clicks with the density $\frac\eta{N_y}f_y\le\frac25h$; this is where $\eta\le\frac25$ enters. (ii) For every $y$ with $z_y\ne0$, a cell of weight $\eta t^2|z_y|^2/N_y$ in
which $A_0=0$, only Bob's outcome $y$ clicks, and the $A_a$ are independent with the means
$\bigl(w_y^*A_aw_y-\langle f_y[a\cdot\lambda>0]\rangle\bigr)/|z_y|^2$. These lie in $[0,1]$ by (4), because the two differences in (4) add up to $|w_y|^2-1=|z_y|^2$. For $z_y=0$ both differences vanish and no cell is needed. (iii) The rest has $A_0=0$ and independent $A_a$ with the means that make Alice's marginals right. For a
projection other than $A_0$ and $1-A_0$ that mean is $\rho_{11}$-weighted, $|a_1|^2+O(t^2)\in(0,1)$, so this is possible for small $t$. Now $P(A_0B_y)$ and $P(A_aB_y)$ are correct for the first outcomes.

*Second outcomes and no clicks.* On the events without a first outcome of $y$, "no click" must have probability $(1-\eta)P(A_a)$ jointly with each $A_a$, and $(1-\eta)t^2$ with $A_0$. In (i) a weight $t^2(1-\eta/N_y)\ge t^2(1-\eta)$ is free; take a part of weight $(1-\eta)t^2$. In the cells of the other measurements never answer "no click". In (iii) do so with the probability
$1-\eta+\epsilon_0+\sum_a\epsilon_a(A_a-\langle A_a\rangle)$: everything outside (iii) has weight $O(t^2)$ and the independent $A_a$ have variances bounded away from zero, so numbers $\epsilon=O(t^2)$ make $P(\text{no click})$ and all $P(A_a,\text{no click})$ exact. In all other events Bob answers with his second outcome. Bob's answers for different $y$ may be drawn independently given the source. $\square$

**Lemma.** *For every $r\ge0$ and $s=2r\sqrt{1-u^2}\cos\varphi+(1-r^2)u$, $\ \langle\min(h(u),4s_+)\rangle\ge1$.*

*Proof.* $s=(1+r^2)\,n\cdot\lambda$ for a unit vector $n$ with $n_u=\frac{1-r^2}{1+r^2}$. Put $\tau=\frac1{1+r^2}$, so $n_u=2\tau-1$. On the half sphere $s>0$ the even part of $h$ averages to $\frac54$ and the odd part $u$ to $\frac{n_u}4$, together $1+\frac\tau2$. Hence the claim is $\langle(h-4s)_+[s>0]\rangle\le\frac\tau2$.
With $n\cdot\lambda=\tau y$ this reads

$$F(\tau)=\int_0^1\bigl\langle(h(u)-4y)_+\bigr\rangle_\psi\,dy\le1,\qquad u=(2\tau-1)\tau y+2\sqrt{\tau(1-\tau)}\sqrt{1-\tau^2y^2}\cos\psi ,$$

as $h\le4$. For $r\to0$ and for $r\to\infty$ the lemma holds with equality. *For $\tau\le\frac{160}{161}$*: $h\ge\frac{23}{12}$, so $h-4y\ge0$ up to $y=\frac{23}{48}$; beyond it use $x_+\le(x+\theta)^2/(4\theta)$. The averages over $\psi$ are then polynomials in $\tau$ and $y$; with 40 values of
$\theta$ on each of 10 intervals of $\tau$ the program proves $F\le1$. *For $r^2\le\frac1{160}$*: $\langle\min(h,4s_+)\rangle=1+r^2-\langle(4s-h)_+\rangle$. With $e=1-u$ and $h-4u=\frac34e(2+e)$, $4s-h\le8r\sqrt{e(2-e)}\cos\varphi-\frac34e(2+e)$ for $u\ge0$, and $4s-h<0$ for $u<0$. It is positive only for
$e<e^*=\frac{512}9r^2$, and $x-a\le x^2/(4a)$ bounds it by $\frac{64}3r^2\cos^2\varphi$ with $\cos\varphi>0$. So the average is at most $\frac83r^2e^*\le r^2$. $\square$

With a numerically optimized $h$ the same construction gives about $0.4098$ instead of $0.4$. It cannot give $3/7$ as it stands.

## 4. Three concrete experiments

`proofs/fixed_settings.json` holds integer measurement rays for $t=1/10$. For each the checker proves a limit from both sides: an explicit local model of *all* statistics at the limit, and a facet that is violated above it.

| Settings (Alice x Bob) | local up to | white noise tolerated at $\eta=0.45$ |
|---|---|---|
| 3 x 3, $I_{3322}$ | 0.444970161472 | 0.0155 % |
| 4 x 3, $I^2_{4322}$ | 0.435611047634 | 0.0390 % |
| 4 x 4, $I^3_{4422}$ | 0.433710796939 | 0.0391 % |

These are limits for the given measurements, not optima over measurements. The violations are tiny, and so is the noise they tolerate. None of this is a proposal for an experiment.

## 5. Larger dimension

The same reduction works for $w_i=(z_i,1)\in\mathbb C^d$. Every list of columns is approached by states of Schmidt rank $d$: take the Schmidt amplitudes $(1,t,\dots,t,t^2)$ and $t\to0$. So each record of `proofs/columns.json` proves that a tree inequality is violated from some efficiency on:

| $d$ | $N$ | shape | $1/\eta$ above | $\eta$ |
|---|---|---|---|---|
| 2 | $\ge3$ | every tree | 7/3 exactly | 0.428571 |
| $N-1$ | $N$ | caterpillar | $N-\frac23$, as a limit | $3/(3N-2)$ |
| 3 | 5 | caterpillar | 3.4190053 | 0.292483 |
| 3 | 6 | two triples | 3.4190161 | 0.292482 |
| 4 | 7 | caterpillar | 4.4236941 | 0.226055 |
| 5 | 8 | caterpillar | 5.4236919 | 0.184376 |

For $N=d+1$ append to the columns $(\pm\frac13,1)$, $(M,1)$ one long column in each new direction. For $d\ge3$ upper bounds are open. In our searches the shape of the tree matters there, by $10^{-5}$.

## 6. The open conjecture

*No state of Schmidt number two violates any Bell inequality with two-outcome measurements of Alice at $\eta\le3/7$.* Evidence besides Theorems 1 to 4, in floating point (`batchnpa/bench/detector.py`, logs in `results/pasc27/round4/detector/`):

- `limit`: the best inequality and the best measurements for $t\to0$. Up to 8 settings for Alice and 10 for Bob, 10,436 starts: 876 came within $10^{-3}$ of $7/3$, none above it.
- `finite`: all inequalities at fixed $t$. Eight sizes from 4 x 4 to 7 x 6 and $t$ from 0.01 to 0.4, 3,181 starts: none above $7/3$. The search is not exhaustive: it can miss known strategies.

A search that finds nothing is no proof. In particular Theorem 4 keeps the number of settings fixed while $t\to0$, and nothing is proven for $1-1/\sqrt2<r<1$ and arbitrary inequalities.

## 7. Earlier work, and what is new

Nobody outside the project has reviewed the proofs on this page yet.

- Brunner, Gisin, Scarani and Simon (PRL 98, 220403, 2007) found numerically that 43 % suffice for qubits with $I_{3322}$. Brunner and Gisin (Phys. Lett. A 372, 3162, 2008, arXiv:0711.3362) list $I^2_{4322}$ and $I^3_{4422}$, note that both improve slightly on
  it, and give about 42.9 % for the second. Vértesi, Pironio and Brunner (PRL 104, 060401, 2010) treat $I_{NN22}$ in large dimension and have numerical evidence at 0.428 for qubits.
- Avis, Imai and Ito proved that the $I_{NN22}$ inequalities are facets (arXiv:math/0505143); triangular elimination (quant-ph/0505060) produces many more families.
- The sphere with the densities $4(n\cdot\lambda)_+$ goes back to models that imitate entangled qubits (Gisin and Gisin, quant-ph/9905018; Renner and Quintino, arXiv:2207.12457).
- We found no proof of an exact qubit limit for any of these inequalities, no inequalities indexed by trees, and no lower bound that holds for all Bell inequalities at once in the weak limit. The search was targeted, not systematic.
- Theorem 2, Theorem 3 with the condition $r\le\frac14$, and a longer proof of Theorem 1 for $I_{NN22}$ and for the balanced tree come from an external work order; we checked them line by line. Theorem 1 for all trees with the function
  $\Psi$, the bound $1-1/\sqrt2$, Theorem 4, and all certificates are from this round.
