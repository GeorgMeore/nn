package main

import (
	"fmt"
	"math"
	"math/rand"

	"nn/mnist"
)

func bug(c bool) {
	if c {
		panic("bug!")
	}
}

// Those are just convenient aliases, I decided against implementing
// a separate "linear algebra" layer and write all math "inline"
// for a couple reasons:
//  1. There's not that much repetition anyway
//  2. I want to try to make computations more or less cache-friendly
//  3. I want to experiment with vectorization later, which will
//     probably be easier to do efficiently without an extra layer
type Vector = []float64
type Matrix = []Vector

// must return f(x) and f'(x)
type Activation = func(float64) (float64, float64)

func relu(x float64) (float64, float64) {
	if x > 0 {
		return x, 1
	}
	return 0, 0
}

func sigmoid(x float64) (float64, float64) {
	s := 1 / (1 + math.Exp(-x))
	return s, s * (1 - s)
}

func tanh(x float64) (float64, float64) {
	t := math.Tanh(x)
	return t, (1 - t*t)
}

func cost(out, target Vector) float64 {
	bug(len(out) != len(target))
	c := 0.0
	for i := range out {
		t := (out[i] - target[i])
		c += t * t
	}
	return c
}

type NN struct {
	f Activation
	b []Vector
	w []Matrix
}

func newnn(f Activation, layers ...int) *NN {
	bug(len(layers) < 2)
	n := NN{
		f: f,
		b: make([]Vector, len(layers)-1),
		w: make([]Matrix, len(layers)-1),
	}
	for l := range n.w {
		bug(layers[l] < 1 || layers[l+1] < 1)
		n.b[l] = make(Vector, layers[l+1])
		n.w[l] = make(Matrix, layers[l+1])
		for j := range n.w[l] {
			n.w[l][j] = make(Vector, layers[l])
		}
	}
	return &n
}

// evaluation context
type E struct {
	n *NN
	a [2]Vector // large enough for any hidden or output layer activations
}

func newevalctx(n *NN) *E {
	e := E{n: n}
	s := 0
	for i := range n.w {
		s = max(s, len(n.w[i]))
	}
	e.a[0] = make(Vector, s)
	e.a[1] = make(Vector, s)
	return &e
}

// NOTE: the return value is valid until the next call
func eval(e *E, in Vector) Vector {
	bug(len(in) != len(e.n.w[0][0]))
	out := Vector(nil)
	for l, w := range e.n.w {
		out = e.a[l%2][:len(w)]
		for i := range w {
			z := e.n.b[l][i]
			for j := range w[i] {
				z += w[i][j] * in[j]
			}
			out[i], _ = e.n.f(z)
		}
		in = out
	}
	return out
}

// NN gradient
type G struct {
	dCdb []Vector // ∂C/∂b
	dCdw []Matrix // ∂C/∂w
	c    float64  // cost value
}

func newgradient(n *NN) *G {
	g := G{
		dCdb: make([]Vector, len(n.w)),
		dCdw: make([]Matrix, len(n.w)),
	}
	for l, w := range n.w {
		g.dCdb[l] = make(Vector, len(w))
		g.dCdw[l] = make(Matrix, len(w))
		for i := range g.dCdw[l] {
			g.dCdw[l][i] = make(Vector, len(w[i]))
		}
	}
	return &g
}

func reset(g *G) {
	g.c = 0.0
	for l := range g.dCdw {
		for i := range g.dCdw[l] {
			for j := range g.dCdw[l][i] {
				g.dCdw[l][i][j] = 0
			}
			g.dCdb[l][i] = 0
		}
	}
}

// training context
type T struct {
	n      *NN
	a      []Vector
	df     []Vector // f'(z)
	target Vector   // expected output
	G               // accumulated gradient
	dCdz   []Vector // ẟ
}

func newtrainctx(n *NN) *T {
	t := T{
		n:    n,
		a:    make([]Vector, len(n.w)+1),
		df:   make([]Vector, len(n.w)),
		G:    *newgradient(n),
		dCdz: make([]Vector, len(n.w)),
	}
	// t.a[0] is assigned to the input in the training code
	for l, w := range n.w {
		t.a[l+1] = make(Vector, len(w))
		t.df[l] = make(Vector, len(w))
		t.dCdz[l] = make(Vector, len(w))
	}
	return &t
}

func forward(t *T) {
	bug(len(t.a[0]) != len(t.n.w[0][0]))
	for l, w := range t.n.w {
		for i := range w {
			z := t.n.b[l][i]
			for j := range w[i] {
				z += w[i][j] * t.a[l][j]
			}
			t.a[l+1][i], t.df[l][i] = t.n.f(z)
		}
	}
}

func ddx(t *T, x *float64, dx float64) float64 {
	v := *x
	*x = v - dx
	forward(t)
	c1 := cost(t.a[len(t.a)-1], t.target)
	*x = v + dx
	forward(t)
	c2 := cost(t.a[len(t.a)-1], t.target)
	*x = v
	return (c2 - c1) / (dx * 2)
}

// calculate the gradient via finite differences (for debugging)
func fdiff(t *T, dx float64) {
	for l := range t.n.w {
		for i := range t.n.w[l] {
			for j := range t.n.w[l][i] {
				t.dCdw[l][i][j] += ddx(t, &t.n.w[l][i][j], dx)
			}
			t.dCdb[l][i] += ddx(t, &t.n.b[l][i], dx)
		}
	}
}

/*
Backpropagation is an algorithm for efficiently computing the gradient
of the cost function with respect to the model parameters (weights and biases).

It's trivial to compute each ∂C/∂w[l][i][j] and ∂C/∂b[l][i], it's just nested
chain rule application (g(u), f(x): d/dx g(f(x)) = (d/du g) * (d/dx f)).
The trick is to avoid duplicate intermediate computations.

Instead of directly going for the full gradient, backprop iteratively computes
a per-node ẟ value. Each parameter's p derivative ∂C/∂p is a sum of long product
chains of the form P*∂z/∂p (where z = w*a + b is the input of the p's neuron).
And ẟ[l][i] is the sum over all P such for the i-th neuron of the l-th layer, and
that's a purely algebraric way to get the formula.

But there's a more intuitive way (although this version is not very rigorous)
of looking at ẟ[l][i] as ∂C/∂z[l][i], the multiplicative factor between a small
input change ∆z[l][i] and the corresponding cost change ∆C.

For the last layer (L) ẟ can be easily computed directly:
  ẟ[L][i] = ∂C/∂z[L][i]
          = ∂C/∂a[L+1][i] * ∂a[L+1][i]/∂z[L][i]
          = 2*(a[L+1][i] - y[i]) * f'(z[L][i])

So let's trace what happens when the input of a hidden layer's neuron changes:

  1. Since output activation a[l+1][i] = f(z[l][i]), we can find its change:
       ∆a[l+1][i] = ∆z[l][i] * f'(z[l][i])
  2. This activation change causes variation in next layer inputs:
     for the j-th next layer neuron its input shifts by ∆a[l+1][i] * w[l+1][j][i].
  3. If we know how those next layer inputs affect the cost (i.e. ẟ[l+1]), we can
     add up those changes (we can sum these, since C(z[l+1]) is differentiable)
     and get:
       ∆C = ∑[j] ∆z[l][i] * f'(z[l][i]) * w[l+1][j][i] * ẟ[l+1][j].

This means that we can recursively compute ẟ going from the output layer to the input
of the network using this formula:

  ẟ[l][i] = ∑[j] f'(z[l][i]) * w[l+1][j][i] * ẟ[l+1][j]

And once you have ẟ, you can easily compute the full gradient.
*/

func backprop(t *T) {
	L := len(t.dCdz) - 1
	for i := range t.dCdz[L] {
		t.dCdz[L][i] = 2 * (t.a[L+1][i] - t.target[i]) * t.df[L][i]
	}
	for l := L - 1; l >= 0; l-- {
		w := t.n.w[l+1]
		for i := range w {
			d := t.dCdz[l+1][i]
			for j := range t.dCdz[l] {
				t.dCdz[l][j] += d * w[i][j]
			}
		}
		for i := range t.dCdz[l] {
			t.dCdz[l][i] *= t.df[l][i]
		}
	}
	for l := range t.dCdz {
		for i := range t.dCdz[l] {
			t.dCdb[l][i] += t.dCdz[l][i]
			for j := range t.dCdw[l][i] {
				t.dCdw[l][i][j] += t.dCdz[l][i] * t.a[l][j]
			}
			t.dCdz[l][i] = 0
		}
	}
}

/*
Fisher–Yates is quite an interesting little algorithm that given
a uniform random number generator produces a uniformly random
permutation of a sequence (i.e. for all p1/p2 = shuffle(s), P(p1) = P(p2))

To prove this fact let's consider a sequence of n possibly repeating
elements: c1(count) of e1, c2 of e2, ..., ck of ek (∑[k]ck = n, and
all e1, ..., ek are distinct).

Let's find the probability of producing a particular permutation
p = (p1, ..., pn) (note that two permutations p1 and p2 are equal if all
of their elements are equal).

If n = 1 then trivially P(p) = 1 = 1!/1!.

Suppose now that n > 1 and pn = ej:

	P(p) = P(pn at step 1) * P((p1, ..., pn-1)|pn at step 1)

Note that (p1, ..., pn-1) is a permutation of the same elements except
ej count is reduced to cj-1. The remaining steps are the same algorithm
run on these n-1 elements, and their choices are independent of the
first one.

Now suppose that ∀ sequences of n-1 elements (c1' of e1', ...)
the algorithm outputs any permutation with probability

	c1'! * c2'! * ... * ck'! / (n - 1)!.

Then

	P(p) = P(pn at step 1) * c1! * ... * (cj - 1)! * ... * ck! / (n - 1)!

If we assume that the index on the first step is chosen uniformly,
the probability of choosing ej is P(pn at step 1) = cj / n. And therefore:

	P(p) = c1! * c2! * ... * ck! / n!

This inductive proof shows that the probability of getting a particular
permutation is constant.
*/
func shuffle[T any](s []T) {
	for i := len(s) - 1; i > 0; i-- {
		j := rand.Intn(i + 1)
		s[i], s[j] = s[j], s[i]
	}
}

func initwb(n *NN) {
	// for now initialize w/b to random values from [0, 1)
	for l := range n.w {
		for i := range n.w[l] {
			for j := range n.w[l][i] {
				n.w[l][i][j] = rand.NormFloat64()
			}
			n.b[l][i] = rand.NormFloat64()
		}
	}
}

func handle(t *T, batch [][2]Vector) {
	reset(&t.G)
	for i := range batch {
		t.a[0], t.target = batch[i][0], batch[i][1]
		forward(t)
		t.c += cost(t.a[len(t.a)-1], t.target)
		backprop(t) //fdiff(t, 0.00001)
	}
}

type TPool struct {
	nproc int
	in    []chan [][2]Vector
	out   chan *G
	t     *T
	g     *G
}

func trainer(n *NN, in chan [][2]Vector, out chan *G) {
	t := newtrainctx(n)
	for ubatch := range in {
		handle(t, ubatch)
		out <- &t.G
	}
}

func startpool(n *NN, nproc int) *TPool {
	bug(nproc < 1)
	p := TPool{nproc: nproc}
	if nproc == 1 {
		// no worker routines/channels, submit does
		// computations synchronously
		p.t = newtrainctx(n)
		return &p
	}
	p.out = make(chan *G, nproc)
	p.in = make([]chan [][2]Vector, nproc)
	for i := range p.in {
		p.in[i] = make(chan [][2]Vector)
		go trainer(n, p.in[i], p.out)
	}
	p.g = newgradient(n)
	return &p
}

// NOTE: the return value is valid until the next call
func submit(p *TPool, batch [][2]Vector) *G {
	if p.nproc == 1 {
		handle(p.t, batch)
		return &p.t.G
	}
	n := len(batch)
	u := n / p.nproc
	m := n - u*p.nproc
	sent := 0
	for i := 0; i < n; sent++ {
		bug(sent >= p.nproc)
		if sent < m {
			p.in[sent] <- batch[i : i+u+1]
			i += u + 1
		} else {
			p.in[sent] <- batch[i : i+u]
			i += u
		}
	}
	// reset while we're waiting for the microbatches to be computed
	reset(p.g)
	for i := 0; i < sent; i++ {
		g := <-p.out
		p.g.c += g.c
		for l := range g.dCdw {
			for i := range g.dCdw[l] {
				for j := range g.dCdw[l][i] {
					p.g.dCdw[l][i][j] += g.dCdw[l][i][j]
				}
				p.g.dCdb[l][i] += g.dCdb[l][i]
			}
		}
	}
	return p.g
}

func stoppool(p *TPool) {
	for i := range p.in {
		close(p.in[i])
	}
}

func train(n *NN, data [][2]Vector, epochs, batchsize, nproc int, rate float64) {
	initwb(n)
	p := startpool(n, nproc)
	defer stoppool(p)
	for e := 0; e < epochs; e++ {
		shuffle(data)
		c := 0.0
		for todo := data; len(todo) > 0; {
			s := min(batchsize, len(todo))
			g := submit(p, todo[:s])
			r := rate / float64(s)
			c += g.c
			for l := range g.dCdw {
				for i := range g.dCdw[l] {
					for j := range g.dCdw[l][i] {
						n.w[l][i][j] -= g.dCdw[l][i][j] * r
					}
					n.b[l][i] -= g.dCdb[l][i] * r
				}
			}
			todo = todo[s:]
		}
		fmt.Printf("epoch %v, total cost %v\n", e, c)
	}
}

func trainxor() {
	n := newnn(sigmoid, 2, 2, 1)
	train(n, [][2]Vector{
		{{1, 1}, {0}},
		{{1, 0}, {1}},
		{{0, 1}, {1}},
		{{0, 0}, {0}},
	}, 100000, 4, 1, .5)
	e := newevalctx(n)
	fmt.Println("-------------------")
	fmt.Println(eval(e, Vector{1, 1}))
	fmt.Println(eval(e, Vector{0, 1}))
	fmt.Println(eval(e, Vector{1, 0}))
	fmt.Println(eval(e, Vector{0, 0}))
}

func validate[T comparable](n *NN, data [][2]Vector, decoder func(Vector) T) {
	e := newevalctx(n)
	c := 0
	for i := range data {
		v := eval(e, data[i][0])
		if decoder(v) == decoder(data[i][1]) {
			c += 1
		}
	}
	fmt.Printf("Valid: %d/%d (%f)\n", c, len(data), float64(c)/float64(len(data)))
}

func mnistdecoder(v Vector) int {
	bug(len(v) != 10)
	m := 0
	for i := range v {
		if v[i] > v[m] {
			m = i
		}
	}
	return m
}

func trainmnist() {
	n := newnn(sigmoid, 784, 30, 10)
	fmt.Println("loading the data")
	data := mnist.Load()
	train(n, data[:10000], 100, 24, 4, 2.0)
	fmt.Println("-------------------")
	validate(n, data[10000:], mnistdecoder)
}

// TODO: concurrent evaluation
func main() {
	trainmnist()
}
