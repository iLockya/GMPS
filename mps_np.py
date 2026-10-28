import numpy as np
from scipy.linalg import expm
from scipy import linalg
import sys, os
import math
from tqdm import tqdm
from time import time


def lq(A):
    Q, R = np.linalg.qr(A.T)
    return R.T, Q.T


def svd_truncate(A, cutoff=1e-15, chi=8):
    try:
        U, s, V = np.linalg.svd(A)
    except:
        U, s, V = linalg.svd(A, lapack_driver="gesvd")
    seff = s[s > cutoff]
    myd = min(len(seff), chi)
    U, seff, V = U[:, :myd], seff[:myd], V[:myd, :]
    fid = np.sqrt(np.dot(seff, seff) / np.dot(s, s))
    return U, seff, V, fid.item()


def random_sequence(N, n=0):
    seq = ()
    if n == 0:
        for k in range(N):
            if np.random.rand() < 0.5:
                seq += (1,)
            else:
                seq += (0,)
    elif n == 1:
        for k in range(N):
            if np.random.rand() < 0.5:
                seq += (1, 0)
            else:
                seq += (0, 1)
    elif n == 2:
        for k in range(N):
            if np.random.rand() < 0.5:
                seq += (1, 0, 0, 1)
            else:
                seq += (0, 1, 1, 0)
    return seq


class MPS:
    def __init__(self, n, d=2, chi=4, cutoff=1.0e-15, dtype=np.complex128):
        self.n = n
        self.d = d
        self.dtype = dtype
        self.chi = chi
        self.cutoff = cutoff
        self.cano = 0  # position of canonicalization
        self.mps = self.init_mps()
        self.obs = self.init_obs()
        self.scaling = 1.0
        self.fidelity = 1.0
        self.cano_to(0)

    def init_mps(self):  # all-zero state, rank-one tensors.
        T = np.zeros(self.d).astype(self.dtype)
        T[0] = 1.0
        T = T.reshape(1, -1, 1)
        return [T] * self.n

    def init_obs(self):
        return [
            np.eye(self.d, dtype=self.dtype).reshape(1, self.d, self.d, 1) / self.d
        ] * self.n

    def norm(self):
        return np.linalg.norm(self.mps[self.cano])

    def normalize(self):
        self.mps[self.cano] = self.mps[self.cano] / self.norm()

    def svd_truncate(self, A):
        U, s, V, fid = svd_truncate(A, cutoff=self.cutoff, chi=self.chi)
        self.fidelity *= fid
        return U, s, V

    def apply_one_site(self, i, U):
        """
        apply U to the i-th index.
        """
        self.mps[i] = np.einsum("ijk,lj->ilk", self.mps[i], U)

    def apply_two_site_nearest(self, i, j, U):
        """
        NOTE: After applying, the cano position is at j!
        """
        U = U.reshape(self.d, self.d, self.d, self.d)
        assert abs(i - j) == 1
        self.cano_to(i)
        si, sj = self.mps[i].shape, self.mps[j].shape
        if j - i == 1:  # --i--j--
            M = np.einsum(
                "abc,cde,mnbd->amne", self.mps[i], self.mps[j], U, optimize=True
            ).reshape(si[0] * si[1], sj[1] * sj[2])
            Ut, s, V = self.svd_truncate(M)
            self.mps[i] = Ut.reshape(si[0], si[1], -1)
            self.mps[j] = (np.diag(s) @ V).reshape(-1, sj[1], sj[2])
        else:  # --j--i--
            M = np.einsum(
                "abc,dea,mnbe->dnmc", self.mps[i], self.mps[j], U, optimize=True
            ).reshape(sj[0] * sj[1], si[1] * si[2])
            Ut, s, V = self.svd_truncate(M)
            self.mps[i] = V.reshape(-1, si[1], si[2])
            self.mps[j] = (Ut @ np.diag(s)).reshape(sj[0], sj[1], -1)
        self.cano = j

    def apply_two_sites(self, i, j, U):
        """
        apply U to i&j sites.
        NOTE: After applying ,the cano position is at j!
        """
        U = U.reshape(self.d, self.d, self.d, self.d)
        if abs(i - j) == 1:
            self.apply_two_site_nearest(i, j, U)
        elif i > j + 1:  # --j--...--i--
            self.move(j, i - 1)
            self.apply_two_site_nearest(i, i - 1, U)
            self.move(i - 1, j)
        elif i < j - 1:  # --i--...--j--
            self.move(j, i + 1)
            self.apply_two_site_nearest(i, i + 1, U)
            self.move(i + 1, j)
        else:
            raise RuntimeError
        assert self.cano == j

    def max_bondim(self):
        return max([i.shape[2] for i in self.mps])

    def _cano_to_right(self):
        """
        move canonical position to cano+1.
        """
        if self.cano == self.n:
            raise  # some error
        s = self.mps[self.cano].shape
        Q, R = np.linalg.qr(self.mps[self.cano].reshape(-1, s[2]))
        self.mps[self.cano] = Q.reshape(s[0], s[1], -1)
        # self.mps[self.cano+1] = R @ self.mps[self.cano + 1] #  I don't know the usage of '@' clearly.
        self.mps[self.cano + 1] = np.einsum("ij,jkl->ikl", R, self.mps[self.cano + 1])
        self.cano = self.cano + 1

    def _cano_to_left(self):
        """
        move canonical position to cano-1.
        """
        if self.cano == 0:
            raise  # some Error
        s = self.mps[self.cano].shape
        L, Q = lq(self.mps[self.cano].reshape(s[0], -1))
        self.mps[self.cano] = Q.reshape(-1, s[1], s[2])
        self.mps[self.cano - 1] = np.einsum("ijk,kl->ijl", self.mps[self.cano - 1], L)
        self.cano = self.cano - 1

    def cano_to(self, idx):
        """
        move canonical position to idx
        """
        if idx == -1:
            idx = len(self.mps) - 1
        if self.cano == idx:  # there is nothing to do
            return
        if self.cano < idx:
            [self._cano_to_right() for _ in range(self.cano, idx)]
        else:
            [self._cano_to_left() for _ in range(self.cano, idx, -1)]
        return 0

    def swap(self, i, j):
        """
        swap index i and index j in mps, i and j must be consecutive indices
        Assuming that canonical form is maintained.
        Default direction is i \to j, that is the canonical position will be j after swap
        The canonicalization is maintained.
        """
        if j < 0 or j > len(self.mps):
            return
        if self.cano != i and self.cano != j:
            self.cano_to(i if abs(self.cano - i) < abs(self.cano - j) else j)

        if abs(i - j) != 1:
            print(
                "swap(): i and j must be consecutive indices, there must be something wrong"
            )
            sys.exit(3)

        if i < j:
            tl = self.mps[i]
            tr = self.mps[j]
        else:
            tl = self.mps[j]
            tr = self.mps[i]

        d0 = tl.shape[0]
        d1 = tr.shape[1]
        d2 = tl.shape[1]
        d3 = tr.shape[2]
        mat = np.einsum("ijk,kab->iajb", tl, tr).reshape(d0 * d1, d2 * d3)  # swaped

        U, s, V = self.svd_truncate(mat)
        if i < j:  # going right
            V = np.diag(s) @ V
            self.mps[i] = U.reshape(d0, d1, -1)
            self.mps[j] = V.reshape(-1, d2, d3)
        else:  # going left
            U = U @ np.diag(s)
            self.mps[j] = U.reshape(d0, d1, -1)
            self.mps[i] = V.reshape(-1, d2, d3)
        self.cano = j
        return 0

    def move(self, a, b):
        """
        move the tensor from index a to index b by swapping consecutive tensors
        """
        error = 0
        if a == b:
            return error
        if a < 0 or b < 0:
            print("move2tail(): idx should be larger than 0")
            sys.exit(0)
        if b > a:
            for i in range(a, b):
                self.swap(i, i + 1)
        else:
            for i in range(a, b, -1):
                self.swap(i, i - 1)
        return error

    def expectation(self):
        V = 1.0
        for i in range(self.n):
            s1 = self.mps[i].shape
            s2 = self.obs[i].shape
            mat = np.einsum(
                "axi,bxyj,cyk->abcijk",
                self.mps[i],
                self.obs[i],
                self.mps[i].conj(),
                optimize=True,
            )
            mat = np.squeeze(mat.reshape(s1[0] * s1[0] * s2[0], s1[2] * s1[2] * s2[3]))
            try:
                V = V @ mat
            except:
                V = V * mat
        return np.real(V)

    def shape(self, idx=math.inf):
        if idx == math.inf:
            if len(self.mps) == 1:
                return [1]
            else:
                return [i.shape[1] for i in self.mps]
        else:
            return self.mps[idx].shape[1]

    def bondim(self, idx=math.inf):
        if idx == math.inf:
            if len(self.mps) == 1:
                return [1]
            else:
                return [i.shape[2] for i in self.mps[:-1]]
        else:
            return self.mps[idx].shape[0], self.mps[idx].shape[2]

    def logdim(self, idx=math.inf):
        """return log of number of elements of the raw tensor"""
        try:
            if len(self.mps) == 0:
                return 0
        except:
            return 0
        if idx != math.inf:
            return math.log2(self.mps[idx].shape[1])
        else:
            return (
                np.log2(np.array([i.shape[1] for i in self.mps]).astype(np.float64))
                .sum()
                .item()
            )
        
    def mid_spectrum(self):
        mid_id = self.n // 2
        self.cano_to(mid_id)
        _, s, _ = np.linalg.svd(self.mps[mid_id].reshape(-1, self.mps[mid_id].shape[2]))
        return s


class RMDmps(MPS):
    def __init__(self, Lx=4, Ly=4, chi=32, J=4 * np.pi,h=20 * np.pi, dJ=1.0, dh=1.2, T=3,
        t=500, dt=3, seed=99999, dis="k", noise=0, nbatch=10, dtype=np.complex64):
        self.Lx = Lx
        self.Ly = Ly
        super().__init__(n=Lx, d=2**Ly, chi=chi, dtype=dtype)
        self.J = J
        self.h = h
        self.dJ = dJ
        self.dh = dh
        self.T = T
        self.t = t
        self.dt = dt
        self.times = self.time_series()
        self.seed = seed
        self.dis = dis
        self.noise = noise
        self.nbatch = nbatch
        self.mps = self.init_mps()
        self.obs = self.init_imbalence()
        N = int(np.ceil(self.t / (self.T * 2**self.noise)))
        np.random.seed(self.seed)
        self.sequences = [random_sequence(N, self.noise) for _ in range(nbatch)]

    def init_mps(self):
        T = np.array([1], dtype=self.dtype)
        for i in range(self.Ly):
            if i % 2 == 0:
                T = np.kron(T, np.array([0, 1], dtype=self.dtype))
            else:
                T = np.kron(T, np.array([1, 0], dtype=self.dtype))
        return [T.reshape(1, self.d, 1)] * self.n

    def _reset(self):
        self.mps = self.init_mps()
        self.fidelity = 1.0
        self.scaling = 1.0

    def print(self):
        print(
            "Model Info: Nx = %d, Ny = %d, chi = %d, J = %.1f*(1 ± %.1f)π, h = %.1f*(1 ± %.1f)π, disorder = %s, T = %d, t = %d, n = %d."
            % (self.Lx, self.Ly, self.chi, self.J / np.pi, self.dJ, self.h / np.pi,
                self.dh,self.dis, self.T, self.t, self.noise,
            )
        )

    def time_series(self):
        ts = list(range(0, self.t + 1, self.T)) + list(range(0, self.t + 1, self.dt))
        return sorted(list(set(ts)))

    def init_imbalence(self):
        imb_on = np.zeros([self.d, self.d])
        for i in range(self.Ly):
            h1 = np.kron(
                np.kron(np.eye(2**i), np.array([[0, 0], [0, 1]])),
                np.eye(2 ** (self.Ly - i - 1)),
            )
            if i % 2 == 0:
                imb_on += h1
            else:
                imb_on -= h1
        imb_on = imb_on / (self.Lx * self.Ly / 2)
        return imb_on

    def entropy(self):
        self.cano_to(0)
        _, s, _ = np.linalg.svd(self.mps[0].reshape(2, -1))
        seff = s[s > 1e-15]
        return -np.dot(seff**2, np.log(seff**2))

    
    def four_qubits_y_entropy(self):
        """
        This is implemented for 13x6 lattice.
        """
        self.cano_to(4)
        l, d, r = self.mps[4].shape
        C = self.mps[4].reshape(l,2,2,2,2,2,2,r).transpose(2,3,4,5,0,1,6,7).reshape(16,-1)
        Mat = np.einsum("ab,cb->ac", C, C.conj())
        lam, _ = np.linalg.eigh(Mat)
        lam = lam[lam>1e-15]
        self.cano_to(0)
        return -np.dot(lam, np.log(lam))
    
    def particle_number(self):
        pars = np.zeros((self.Ly, self.Lx))
        nlist = []
        for k in range(self.Ly):
            n_k = np.kron(
                np.kron(np.eye(2**k, dtype=self.dtype), np.array([[0,0],[0,1]], dtype=self.dtype)),
                np.eye(2**(self.Ly-k-1), dtype=self.dtype)
            )
            nlist.append(n_k)
        for x in range(self.Lx):
            self.cano_to(x)
            Mat = np.einsum("abc,adc->bd", self.mps[x], self.mps[x].conj())
            for y in range(self.Ly):
                n_xy = np.real( np.trace(nlist[y] @ Mat))
                pars[y,x] = n_xy
        return pars

    
    def four_qubits_x_entropy(self):
        self.cano_to(4)
        l,_,r = self.mps[4].shape
        C = self.mps[4].reshape(l,2,2,2,2,2,2,r).transpose(0,1,2,4,5,6,3,7).reshape(-1, 2*r)
        _, Mat = np.linalg.qr(C)
        Mat = Mat.reshape(-1,2,r)

        C = np.einsum("abc,cde->abde",Mat, self.mps[5])
        l,_,_,r = C.shape
        C = C.reshape(l,2,2,2,2,2,2,2,r).transpose(0,2,3,5,6,7,1,4,8).reshape(-1,4*r)
        _,Mat = np.linalg.qr(C)
        Mat = Mat.reshape(-1,4,r)

        C = np.einsum("abc,cde->abde",Mat, self.mps[6])
        l,_,_,r = C.shape
        C = C.reshape(l,4,2,2,2,2,2,2,r).transpose(0,2,3,5,6,7,1,4,8).reshape(-1,8*r)
        _,Mat = np.linalg.qr(C)
        Mat = Mat.reshape(-1,8,r)

        C = np.einsum("abc,cde->abde",Mat, self.mps[7])
        l,_,_,r = C.shape
        C = C.reshape(l,8,2,2,2,2,2,2,r).transpose(0,2,3,5,6,7,8,1,4).reshape(-1,16)
        Mat = np.einsum("ba,bc->ac", C, C.conj())
        lam, _ = np.linalg.eigh(Mat)
        lam = lam[lam>1e-15]
        self.cano_to(0)
        return -np.dot(lam, np.log(lam))
    
        
        

    def gen_ons(self, h, J):
        H = np.zeros([self.d, self.d])
        # on site potential
        for i in range(1, self.Ly, 2):
            H += np.kron(
                np.kron(np.eye(2**i), 2 * h * np.array([[0, 0], [0, 1]])),
                np.eye(2 ** (self.Ly - i - 1)),
            )
        for i in range(self.Ly - 1):
            H += np.kron(np.kron(np.eye(2**i),J* np.array([[0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]])),
                         np.eye(2 ** (self.Ly - i - 2)),
            )
        return H.astype(self.dtype)

    def imbalence_exp(self):
        obsv = 0.0
        for i in range(self.n):
            self.cano_to(i)
            obsv += np.real(
                np.einsum("abc,bd,adc->", self.mps[i].conj(), self.obs, self.mps[i],optimize=True)
            )
        self.cano_to(0)
        return obsv

    def gen_hop(self, h, J):
        return J * np.array(
            [[0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
        ).astype(self.dtype)

    def apply_hopping_term(self, i, j, U):
        """
        For group mps, extract the applied dimension.
        """
        self.cano_to(i)
        U = U.reshape(2, 2, 2, 2)
        if j - i > 0:
            tl = self.mps[i]
            tr = self.mps[j]
        else:
            tl = self.mps[j]
            tr = self.mps[i]
        sl, sr = tl.shape, tr.shape
        tl = tl.reshape(sl[0], *[2] * self.Ly, sl[2])
        tr = tr.reshape(sr[0], *[2] * self.Ly, sr[2]).transpose(
            0, *[_ for _ in range(self.Ly, 0, -1)], self.Ly + 1
        )
        pl = [0] + [_ % self.Ly + 1 for _ in range(-1, self.Ly - 1)] + [self.Ly + 1]
        pr = [0] + [_ % self.Ly + 1 for _ in range(1, self.Ly + 1)] + [self.Ly + 1]
        for _ in range(self.Ly):
            Ql, Rl = np.linalg.qr(tl.reshape(sl[0] * 2 ** (self.Ly - 1), -1))
            Lr, Qr = lq(tr.reshape(-1, sr[2] * 2 ** (self.Ly - 1)))
            dl, dr = Rl.shape[0], Lr.shape[1]
            mat = np.einsum("abc,cde,fgbd->afge", Rl.reshape(dl, 2, -1), Lr.reshape(-1, 2, dr), U, optimize=True,).reshape(2 * dl, 2 * dr)
            Ut, s, V = self.svd_truncate(mat)
            if j - i > 0:
                V = np.diag(s) @ V
            else:
                Ut = Ut @ np.diag(s)
            tl = (
                (Ql @ Ut.reshape(dl, -1))
                .reshape(sl[0], *[2] * self.Ly, len(s))
                .transpose(pl)
            )
            tr = (
                (V.reshape(-1, dr) @ Qr)
                .reshape(len(s), *[2] * self.Ly, sr[2])
                .transpose(pr)
            )
        tr = tr.transpose(0, *[k for k in range(self.Ly, 0, -1)], self.Ly + 1)
        if j - i > 0:
            self.mps[i] = tl.reshape(sl[0], self.d, len(s))
            self.mps[j] = tr.reshape(len(s), self.d, sr[2])
        else:
            self.mps[i] = tr.reshape(len(s), self.d, sr[2])
            self.mps[j] = tl.reshape(sl[0], self.d, len(s))
        self.cano = j
        return 0

    def trotter_step(self, Up, Uk, dt):
        Up_t = np.linalg.matrix_power(Up, dt)
        Uk_t = np.linalg.matrix_power(Uk, dt)
        [self.apply_one_site(i, Up_t) for i in range(self.n)]
        for i in range(self.n - 1):
            # self.apply_two_sites(i, i+1, Uk_t)
            self.apply_hopping_term(i, i + 1, Uk_t)
        for i in range(self.n - 1, 0, -1):
            # self.apply_two_sites(i, i-1, Uk_t)
            self.apply_hopping_term(i, i - 1, Uk_t)
        [self.apply_one_site(i, Up_t) for i in range(self.n)]

    def time_evolution(self, seq, reset=True):
        if reset:
            self._reset()

        imb = [1.0]
        tim = [0.0]
        spm = []
        #fid = [1.0]
        ent = [self.entropy()]
        print(self.entropy())
        #ent_x = [self.four_qubits_x_entropy()]
        #ent_y = [self.four_qubits_y_entropy()]
        pars = [self.particle_number()]
        if self.dis == "p":
            Up1 = expm(-5e-4j * self.gen_ons((1 + self.dh) * self.h, self.J))
            Up0 = expm(-5e-4j * self.gen_ons((1 - self.dh) * self.h, self.J))
            Uk1 = expm(-5e-4j * self.gen_hop((1 + self.dh) * self.h, self.J))
            Uk0 = expm(-5e-4j * self.gen_hop((1 - self.dh) * self.h, self.J))
        else:
            Up1 = expm(-5e-4j * self.gen_ons(self.h, (1 + self.dJ) * self.J))
            Up0 = expm(-5e-4j * self.gen_ons(self.h, (1 - self.dJ) * self.J))
            Uk1 = expm(-5e-4j * self.gen_hop(self.h, (1 + self.dJ) * self.J))
            Uk0 = expm(-5e-4j * self.gen_hop(self.h, (1 - self.dJ) * self.J))
        for k, t in tqdm(
            enumerate(self.times[:-1]), desc="Time evolution", leave=False
        ):
        #for k,t in enumerate(self.times[:-1]):
            dt = self.times[k + 1] - t
            if seq[t // self.T] == 0:
                self.trotter_step(Up1, Uk1, dt)
            else:
                self.trotter_step(Up0, Uk0, dt)
            self.normalize()
            if self.times[k + 1] % self.T == 0:
                imb.append(self.imbalence_exp())
                #print(imb[-1])
                tim.append(self.times[k + 1] * 1e-3)
                #fid.append(self.fidelity / fid_re)
                #fid_re = self.fidelity
                ent.append(self.entropy())
                #ent_x.append(self.four_qubits_x_entropy())
                #ent_y.append(self.four_qubits_y_entropy())
                # pars.append(self.particle_number())
                #print(self.mid_spectrum())
                spm.append(self.mid_spectrum())
        return np.array(spm)
        #return np.array(imb), np.array(ent)
        #return np.array(tim), np.array(imb), np.array(fid), np.array(ent)
        #return np.array(tim), np.array(imb), np.array(fid), np.array(ent), np.array(ent_x), np.array(ent_y)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="")
    parser.add_argument("-Lx", type=int, default=13)
    parser.add_argument("-Ly", type=int, default=6)
    parser.add_argument("-chi", type=int, default=64)
    parser.add_argument("-J", type=float, default=4 * np.pi)
    parser.add_argument("-u", type=float, default=20 * np.pi)
    parser.add_argument("-dJ", type=float, default=1.0)
    parser.add_argument("-du", type=float, default=1.2)
    parser.add_argument("-T", type=int, default=8)
    parser.add_argument("-t", type=int, default=1600)
    parser.add_argument("-dt", type=int, default=4)
    parser.add_argument("-seed", type=int, default=1126)
    parser.add_argument("-n", type=int, default=0, help="random level 0,1,2")
    parser.add_argument(
        "-dis", type=str, default="p", help="k for hopping and p for on-site"
    )
    parser.add_argument("-nbatch", type=int, default=10)

    args = parser.parse_args()

    model = RMDmps(Lx=args.Lx, Ly=args.Ly, chi=args.chi, J=args.J, h=args.u, dJ=args.dJ,
        dh=args.du, T=args.T, t=args.t, dt=args.dt, seed=args.seed, dis=args.dis,
        noise=args.n, nbatch=args.nbatch, dtype=np.complex64,
    )
    model.print()

    dir = f"data/{args.Lx}x{args.Ly}_J{args.J/(2*np.pi)}_h{args.u/(2*np.pi)}_dJ{args.dJ}_dh{args.du}_totalparticle"
    if not os.path.exists(dir):
        os.makedirs(dir)
    file_name = dir + f"/n{args.n}_{args.dis}_T{args.T}_c{args.chi}_gmps"

    particles = []
    #for k in tqdm(range(model.nbatch), desc="Processing"):
    #    seq = model.sequences[k]
        #times, imb, fid, ent, ent_x, ent_y = model.time_evolution(seq)
    #    pars = model.time_evolution(seq)
    #    particles.append(pars)
    #    result = np.stack(particles)
        #times, imb, fid, ent = model.time_evolution(seq)
        #imb_list.append(imb)
        #fid_list.append(fid)
        #ent_list.append(ent)
        #ent_x_list.append(ent_x)
        #ent_y_list.append(ent_y)
        #result = np.vstack((times, fid_list, imb_list, ent_list))
        #result = np.vstack((times, ent_x_list, ent_y_list))
    #    np.save(file_name, result)
    seq = [0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0]
    seq = [0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0]
    #seq = [0, 1, 1, 0, 0, 1, 0, 1, 0]
    spm = model.time_evolution(seq)
    np.save("gmps_spm", spm)
    #np.savetxt(f"gmps_imb_Lx{args.Lx}_Ly{args.Ly}_{args.chi}.txt", imb, delimiter=',')
    #np.savetxt(f"gmps_ent_Lx{args.Lx}_Ly{args.Ly}_{args.chi}.txt", ent, delimiter=',')