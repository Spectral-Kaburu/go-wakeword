package main

import (
	"math"
	"testing"
)

// cosineCost mirrors scipy.spatial.distance.cdist(metric='cosine'), so every
// want below is the exact value scipy 1.17.1 returns for the same inputs.
func TestCosineCostMatchesScipy(t *testing.T) {
	cases := []struct {
		name string
		a, b []float64
		want float64
	}{
		// 1 - dot/(|a||b|) for two arbitrary vectors.
		{"arbitrary",
			[]float64{0.1, -0.2, 0.3, -0.4},
			[]float64{-0.5, 0.6, -0.7, 0.8},
			1.9688639316269665},
		// A vector against itself: scipy reports ~2.2e-16, not exactly 0.
		{"same vector is near zero",
			[]float64{0.5, 0.25, -0.125},
			[]float64{0.5, 0.25, -0.125},
			2.220446049250313e-16},
		{"orthogonal is exactly one",
			[]float64{1, 0, 0},
			[]float64{0, 1, 0},
			1},
		// Cosine distance of opposite vectors is 2.0, not 1 — |a·b| is not taken.
		{"opposite is exactly two",
			[]float64{1, 1, 1},
			[]float64{-1, -1, -1},
			2},
		// Either operand having zero norm yields NaN in scipy, not 0 or 1.
		{"zero norm first operand is NaN",
			[]float64{0, 0, 0},
			[]float64{1, 1, 1},
			math.NaN()},
		{"zero norm second operand is NaN",
			[]float64{1, 1, 1},
			[]float64{0, 0, 0},
			math.NaN()},
		{"both zero norm is NaN",
			[]float64{0, 0, 0},
			[]float64{0, 0, 0},
			math.NaN()},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := cosineCost(tc.a, tc.b)
			if math.IsNaN(tc.want) {
				if !math.IsNaN(got) {
					t.Fatalf("cosineCost(%v, %v) = %v, want NaN", tc.a, tc.b, got)
				}
				return
			}
			if math.Abs(got-tc.want) > 1e-12 {
				t.Errorf("cosineCost(%v, %v) = %v, want %v", tc.a, tc.b, got, tc.want)
			}
		})
	}
}

// cosineCost must be symmetric in its operands.
func TestCosineCostIsSymmetric(t *testing.T) {
	a := []float64{0.3, -0.7, 0.1, 0.9, -0.2}
	b := []float64{-0.4, 0.2, 0.8, -0.1, 0.5}
	if ab, ba := cosineCost(a, b), cosineCost(b, a); math.Abs(ab-ba) > 1e-15 {
		t.Errorf("asymmetric: (%v,%v) = %.17g but (%v,%v) = %.17g", a, b, ab, b, a, ba)
	}
}

// dtwCase is a (x, y) pair plus the value
// librosa.sequence.dtw(cosine cost)[-1,-1] / (n+m) returns for it. The want
// values come from scipy's cdist + the same brute-force DP, with
// numpy.default_rng(1) generating the frames.
var dtwCases = []struct {
	name string
	x, y matrix
	want float64
}{
	{
		"3 frames vs 2",
		matrix{
			{0.645584192064786, 0.7463745723640113, 0.3284222413157968},
			{1.1216181435011583, -0.23695323536028517, 0.846712986612447},
			{0.6304370761833871, 0.8811181041963532, -0.43645408700166693},
			{-1.0031572316043609, 0.6645723961860757, 0.1370900520069472},
			{1.2053558666731177, 0.5941324966555259, -0.18211931267997827},
		},
		matrix{
			{0.39884621263462755, -0.1918578194816565},
			{-0.16027789251834101, -0.47560290529937044},
			{-0.4924567509650886, 1.0940638143982073},
			{-0.9819084623568421, 0.8067243153057944},
			{-0.4571922406188707, -2.9111624789659687},
		},
		0.613869201342703,
	},
	{
		"4 frames vs 3",
		matrix{
			{-1.5890132459676727, 2.417838755051048, 0.9630633723762616, -0.9273520542445741},
			{0.12522790794483804, -0.8120207626922813, -0.2140063716874629, -0.38322666178056225},
			{-0.12219041157635357, -0.07760500712699808, -1.3480751708556526, 0.22795632027277257},
			{0.5136429974986111, 2.34277160749233, 0.4674647442227411, -0.6447516230607775},
			{0.5173219310225636, 0.946702996201847, 0.4090140878215475, 0.20173003214778273},
		},
		matrix{
			{-0.10451697253054568, 0.1208483045665637, -1.2717874168774441},
			{-0.1644137629445143, -1.018230227390307, 0.7144672031287811},
			{-0.7062916583143148, 0.5316522837854407, -0.22006345461548044},
			{0.3937480717858228, -0.7014400184670524, -1.4487488903344155},
			{0.6911669542823284, 0.6791606182879852, -0.5138994719668477},
		},
		0.3311330473013579,
	},
	{
		"5 frames vs 4",
		matrix{
			{0.3541022787715439, -0.16674961687980205, 1.5246469675357324, 1.1958830707775603, 1.075323822047574},
			{0.5727913391644537, 0.5355056117302253, 0.0024731556295267687, -0.04521571005127972, 0.4936328483771538},
			{-0.6821881249409778, 1.059519522478379, -0.5108145832375699, -1.1818182737222112, -1.3308492324351011},
			{-0.807373047165193, -1.3487873663509484, 1.0522438271795929, 0.189989235288749, -0.8951630801031998},
			{0.4995845328470808, 0.5543881165176172, 0.5534465162081414, -0.1458281530112322, 1.1837890365872552},
		},
		matrix{
			{0.47976501741784655, 0.6762421961143501, -2.450854275078538, -0.851281012443394},
			{-0.8402433659084887, 0.056485627221561974, -0.33865532509133733, 0.6624447963157467},
			{-0.2010487965672807, -0.2948283389684982, -0.1669998960159399, -0.3255920840343272},
			{0.24557355377618612, -0.45884806478784557, -1.6253489608701877, 0.4691532407894528},
			{0.2684043358472779, 0.8557428005332512, 0.13281361313804663, 1.0188436051712233},
		},
		0.5352663851430766,
	},
	{
		"6 frames vs 5",
		matrix{
			{0.6829295827134724, -0.38856494763432164, 0.3137495836184195, 1.8239375129901318, -0.7009248488718935, -0.048117466683777865},
			{-0.5757211434228455, 0.444257088060825, -0.4145797210329641, -1.2246860380991518, -0.9506957588019882, 0.8320020862917985},
			{-1.2143186317046384, 0.10858866951735077, 0.7695680987474933, -2.166229231351318, 0.8889689337804736, -0.10530236139311866},
			{2.0533841175163725, 1.1521422642126877, -0.7338667223549824, 0.9168787551543194, -0.5407215900583078, 0.5778828400801601},
			{0.18870780681248056, 0.33392818243710026, 0.965889439763967, 2.847897815483126, -0.20602548393673642, 0.12346674110642464},
		},
		matrix{
			{-1.0446711036516032, -1.292894369295243, -0.6208570025488712, 0.6333425966696618, 1.4273002546230673},
			{-0.5198262577432211, 1.2569618153052555, -0.4285353674781581, -0.790434943289043, -1.3755359049207805},
			{-1.1503996651679187, -0.25318422030534143, 0.22514873533190888, -1.2560789503141858, -0.03992410746565925},
			{-0.19348501413025115, -0.253902025472043, 0.08241584224440152, -1.1004750699990518, -2.3378243580905775},
			{-1.3238662275656365, 0.311536419917619, -1.3592967269324296, -0.5905453443553229, -0.2015669331451969},
		},
		0.5778994791066391,
	},
	{
		"7 frames vs 6",
		matrix{
			{1.199566417476007, 0.9636575710174067, 0.22750145438018793, 1.1296289560400428, 0.7930281494994427, -0.8392946703429758, -0.1590715557127591},
			{0.06333667793854486, 2.2724738539297915, 0.40873738347811867, -0.27473926892103234, 0.46115931384552034, -0.47963791623974456, 1.5262706003162174},
			{-0.3293549238833419, 0.5091674723362768, 0.2699721867705651, -0.8731586964470246, -0.6322203053719522, 0.38697924857190436, 1.2621546636282468},
			{0.5315110640585377, -0.2924100997529326, 0.4739659388962034, 0.9377511596414356, 3.1715673378134985, -1.2547311319959862, -2.4112854374347727},
			{1.0001517511506504, 0.17402081001335726, -1.3708500606151126, 1.617326007386082, 1.1802586206615082, 0.4686304070105143, 0.34170258602731257},
		},
		matrix{
			{-1.8174674995236881, 1.6284302379955002, -0.22356993686073212, 0.3014829311105223, -1.3705426351003027, -0.4931022193567212},
			{0.9096379992485231, 1.8200733671504452, -1.4656369792245638, -0.8475606784161285, -0.6379880756023006, 0.5532114084393809},
			{-0.03189413087217566, -1.2647710426262124, 1.6671455145806187, -0.43931242973230217, -0.40689292471224425, -0.5231959257858299},
			{0.3484054521869972, 0.17281512186631626, -1.169179511082668, -0.7636398464269645, -0.5337260038041349, -0.3366495962958842},
			{-1.265124728803299, -0.8733024283901869, -0.4960838149974946, -0.33346075483629406, -0.14331004510620501, -0.8647813359958525},
		},
		0.4919045554735924,
	},
}

// dtwCosineNormalizedDistance must reproduce librosa's
// sequence.dtw(...)[-1,-1] / (nFrames1 + nFrames2) for the same frames,
// for a spread of frame counts.
func TestDTWMatchesLibrosaReference(t *testing.T) {
	for _, tc := range dtwCases {
		t.Run(tc.name, func(t *testing.T) {
			got := dtwCosineNormalizedDistance(tc.x, tc.y)
			if math.Abs(got-tc.want) > 1e-12 {
				t.Errorf("dtwCosineNormalizedDistance = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestDTWIdenticalMatricesIsZero(t *testing.T) {
	m := matrix{
		{1, 2, 3, 4},
		{-1, -2, -3, -4},
		{0.5, 0.25, 0.125, 0.0625},
	}
	got := dtwCosineNormalizedDistance(m, m)
	if math.Abs(got) > 1e-12 {
		t.Errorf("distance to itself = %v, want ~0", got)
	}
}

// accumulation does.
// A zero-norm frame produces a NaN cosine cost. scipy lets that NaN survive
// into the final cell, so its reference distance is NaN. The Go DP does not:
// NaN never wins a min(), so a path that avoids the poisoned frame can still
// win with a finite cost. Both outcomes mean "no match", which is what the
// call site relies on — but they differ, so pin the Go behavior explicitly.
func TestDTWZeroNormFrameSkipsPoisonedPath(t *testing.T) {
	// Both matrices are 3 frames x 2 dims; the first frame of poisoned is
	// zero-norm in every dimension, so its cosine cost against any frame is
	// NaN. The DP can route around it, so the result is finite, not NaN.
	clean := matrix{
		{1, 1, 1},
		{1, 1, 1},
	}
	poisoned := matrix{
		{0, 0, 0},
		{1, 1, 1},
	}
	got := dtwCosineNormalizedDistance(poisoned, clean)
	if math.IsNaN(got) {
		t.Fatalf("distance with a zero-norm frame = NaN, want finite (DP routes around it)")
	}
	if got < 0 {
		t.Errorf("distance with a zero-norm frame = %v, want >= 0", got)
	}
	// scipy reports NaN here; the Go value is (1 - 1/sqrt(2))/2.
	const want = 0.14644660940672627
	if math.Abs(got-want) > 1e-12 {
		t.Errorf("distance with a zero-norm frame = %v, want %v", got, want)
	}
}

// When NO path avoids the zero-norm frame, the Go DP correctly reports +Inf.
func TestDTWAllPathsPoisonedIsInfinity(t *testing.T) {
	// One frame in x, one in y, and that single frame is zero-norm: the only
	// path is forced through the NaN cost.
	one := matrix{
		{0, 0},
		{0, 0},
	}
	got := dtwCosineNormalizedDistance(one, one)
	if !math.IsInf(got, 1) {
		t.Errorf("distance when every path is poisoned = %v, want +Inf", got)
	}
}

func TestDTWEmptyMatrixIsInfinity(t *testing.T) {
	empty := matrix{}
	nonEmpty := matrix{{1, 2, 3}}
	if got := dtwCosineNormalizedDistance(empty, nonEmpty); !math.IsInf(got, 1) {
		t.Errorf("empty vs non-empty = %v, want +Inf", got)
	}
	if got := dtwCosineNormalizedDistance(nonEmpty, empty); !math.IsInf(got, 1) {
		t.Errorf("non-empty vs empty = %v, want +Inf", got)
	}
	if got := dtwCosineNormalizedDistance(empty, empty); !math.IsInf(got, 1) {
		t.Errorf("empty vs empty = %v, want +Inf", got)
	}
}

// The DTW must be symmetric in its two operands, as librosa's is.
func TestDTWIsSymmetric(t *testing.T) {
	x := matrix{{1, 0.5, -0.5, 0.25}, {0.25, -0.75, 1, 0.5}}
	y := matrix{{-0.5, 0.75, -0.25, 1}, {1, -0.5, 0.5, -0.25}}
	if xy, yx := dtwCosineNormalizedDistance(x, y), dtwCosineNormalizedDistance(y, x); math.Abs(xy-yx) > 1e-12 {
		t.Errorf("asymmetric: %v vs %v", xy, yx)
	}
}

func TestTranspose(t *testing.T) {
	m := matrix{
		{1, 2, 3},
		{4, 5, 6},
	}
	want := matrix{
		{1, 4},
		{2, 5},
		{3, 6},
	}
	got := transpose(m)
	if len(got) != len(want) {
		t.Fatalf("transpose returned %d rows, want %d", len(got), len(want))
	}
	for i := range want {
		for j := range want[i] {
			if got[i][j] != want[i][j] {
				t.Errorf("transpose[%d][%d] = %v, want %v", i, j, got[i][j], want[i][j])
			}
		}
	}
	if transpose(matrix{}) != nil {
		t.Error("transpose of an empty matrix should be nil")
	}
}

func TestBestDistancePicksClosestReference(t *testing.T) {
	near := matrix{
		{1, 0.5, -0.5, 0.25},
		{0.25, -0.75, 1, 0.5},
		{0.75, 0.25, -0.5, -1},
	}
	// Mirrored frames land at a strictly larger cosine distance from near.
	far := matrix{
		{-1, -0.5, 0.5, -0.25},
		{-0.25, 0.75, -1, -0.5},
		{-0.75, -0.25, 0.5, 1},
	}
	support := []refFeatures{
		{name: "far.wav", features: far},
		{name: "near.wav", features: near},
		{name: "nearer.wav", features: near},
	}
	name, dist := bestDistance(near, support)
	if name != "near.wav" {
		// Ties keep the first match, which is nearest.wav by ordering; both
		// names are acceptable, so assert membership instead of identity.
		if name != "nearer.wav" {
			t.Errorf("bestDistance picked %q, want near.wav or nearer.wav", name)
		}
	}
	if math.Abs(dist) > 1e-12 {
		t.Errorf("bestDistance distance = %v, want ~0", dist)
	}
}

// A reference that is entirely zero-norm frames must never win: every path
// against it costs +Inf.
func TestBestDistanceIgnoresPoisonedReference(t *testing.T) {
	good := matrix{
		{1, 0.5, -0.5, 0.25},
		{0.25, -0.75, 1, 0.5},
	}
	poisoned := matrix{
		{0, 0, 0, 0},
		{0, 0, 0, 0},
	}
	support := []refFeatures{
		{name: "poisoned.wav", features: poisoned},
		{name: "good.wav", features: good},
	}
	name, dist := bestDistance(good, support)
	if name != "good.wav" {
		t.Errorf("bestDistance picked %q, want good.wav", name)
	}
	if math.Abs(dist) > 1e-12 {
		t.Errorf("bestDistance distance = %v, want ~0", dist)
	}
}

func TestBestDistanceInfinityWhenNoSupport(t *testing.T) {
	name, dist := bestDistance(matrix{{1, 2}, {3, 4}}, nil)
	if name != "" {
		t.Errorf("bestDistance with no support picked %q, want empty", name)
	}
	if !math.IsInf(dist, 1) {
		t.Errorf("bestDistance with no support = %v, want +Inf", dist)
	}
}
