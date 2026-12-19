//! Scalar Keccak-f[1600], SHAKE128, and SHAKE256 reference implementation.

pub const SHAKE128_RATE: usize = 168;
pub const SHAKE256_RATE: usize = 136;

pub const KECCAK_RC: [u64; 24] = [
    0x0000_0000_0000_0001, 0x0000_0000_0000_8082,
    0x8000_0000_0000_808a, 0x8000_0000_8000_8000,
    0x0000_0000_0000_808b, 0x0000_0000_8000_0001,
    0x8000_0000_8000_8081, 0x8000_0000_0000_8009,
    0x0000_0000_0000_008a, 0x0000_0000_0000_0088,
    0x0000_0000_8000_8009, 0x0000_0000_8000_000a,
    0x0000_0000_8000_808b, 0x8000_0000_0000_008b,
    0x8000_0000_0000_8089, 0x8000_0000_0000_8003,
    0x8000_0000_0000_8002, 0x8000_0000_0000_0080,
    0x0000_0000_0000_800a, 0x8000_0000_8000_000a,
    0x8000_0000_8000_8081, 0x8000_0000_0000_8080,
    0x0000_0000_8000_0001, 0x8000_0000_8000_8008,
];

#[inline]
pub fn keccak_f1600_scalar(st: &mut [u64; 25]) {
    let mut aba = st[0];  let mut abe = st[1];  let mut abi = st[2];  let mut abo = st[3];  let mut abu = st[4];
    let mut aga = st[5];  let mut age = st[6];  let mut agi = st[7];  let mut ago = st[8];  let mut agu = st[9];
    let mut aka = st[10]; let mut ake = st[11]; let mut aki = st[12]; let mut ako = st[13]; let mut aku = st[14];
    let mut ama = st[15]; let mut ame = st[16]; let mut ami = st[17]; let mut amo = st[18]; let mut amu = st[19];
    let mut asa = st[20]; let mut ase = st[21]; let mut asi = st[22]; let mut aso = st[23]; let mut asu = st[24];

    for round in (0..24).step_by(2) {
        // Round 0
        let bca = aba ^ aga ^ aka ^ ama ^ asa;
        let bce = abe ^ age ^ ake ^ ame ^ ase;
        let bci = abi ^ agi ^ aki ^ ami ^ asi;
        let bco = abo ^ ago ^ ako ^ amo ^ aso;
        let bcu = abu ^ agu ^ aku ^ amu ^ asu;

        let da = bcu ^ bce.rotate_left(1);
        let de = bca ^ bci.rotate_left(1);
        let di = bce ^ bco.rotate_left(1);
        let do_ = bci ^ bcu.rotate_left(1);
        let du = bco ^ bca.rotate_left(1);

        aba ^= da; let bca = aba;
        age ^= de; let bce = age.rotate_left(44);
        aki ^= di; let bci = aki.rotate_left(43);
        amo ^= do_; let bco = amo.rotate_left(21);
        asu ^= du; let bcu = asu.rotate_left(14);
        let mut eba = bca ^ ((!bce) & bci);
        eba ^= KECCAK_RC[round];
        let mut ebe = bce ^ ((!bci) & bco);
        let mut ebi = bci ^ ((!bco) & bcu);
        let mut ebo = bco ^ ((!bcu) & bca);
        let mut ebu = bcu ^ ((!bca) & bce);

        abo ^= do_; let bca = abo.rotate_left(28);
        agu ^= du; let bce = agu.rotate_left(20);
        aka ^= da; let bci = aka.rotate_left(3);
        ame ^= de; let bco = ame.rotate_left(45);
        asi ^= di; let bcu = asi.rotate_left(61);
        let mut ega = bca ^ ((!bce) & bci);
        let mut ege = bce ^ ((!bci) & bco);
        let mut egi = bci ^ ((!bco) & bcu);
        let mut ego = bco ^ ((!bcu) & bca);
        let mut egu = bcu ^ ((!bca) & bce);

        abe ^= de; let bca = abe.rotate_left(1);
        agi ^= di; let bce = agi.rotate_left(6);
        ako ^= do_; let bci = ako.rotate_left(25);
        amu ^= du; let bco = amu.rotate_left(8);
        asa ^= da; let bcu = asa.rotate_left(18);
        let mut eka = bca ^ ((!bce) & bci);
        let mut eke = bce ^ ((!bci) & bco);
        let mut eki = bci ^ ((!bco) & bcu);
        let mut eko = bco ^ ((!bcu) & bca);
        let mut eku = bcu ^ ((!bca) & bce);

        abu ^= du; let bca = abu.rotate_left(27);
        aga ^= da; let bce = aga.rotate_left(36);
        ake ^= de; let bci = ake.rotate_left(10);
        ami ^= di; let bco = ami.rotate_left(15);
        aso ^= do_; let bcu = aso.rotate_left(56);
        let mut ema = bca ^ ((!bce) & bci);
        let mut eme = bce ^ ((!bci) & bco);
        let mut emi = bci ^ ((!bco) & bcu);
        let mut emo = bco ^ ((!bcu) & bca);
        let mut emu = bcu ^ ((!bca) & bce);

        abi ^= di; let bca = abi.rotate_left(62);
        ago ^= do_; let bce = ago.rotate_left(55);
        aku ^= du; let bci = aku.rotate_left(39);
        ama ^= da; let bco = ama.rotate_left(41);
        ase ^= de; let bcu = ase.rotate_left(2);
        let mut esa = bca ^ ((!bce) & bci);
        let mut ese = bce ^ ((!bci) & bco);
        let mut esi = bci ^ ((!bco) & bcu);
        let mut eso = bco ^ ((!bcu) & bca);
        let mut esu = bcu ^ ((!bca) & bce);

        // Round 1
        let bca = eba ^ ega ^ eka ^ ema ^ esa;
        let bce = ebe ^ ege ^ eke ^ eme ^ ese;
        let bci = ebi ^ egi ^ eki ^ emi ^ esi;
        let bco = ebo ^ ego ^ eko ^ emo ^ eso;
        let bcu = ebu ^ egu ^ eku ^ emu ^ esu;

        let da = bcu ^ bce.rotate_left(1);
        let de = bca ^ bci.rotate_left(1);
        let di = bce ^ bco.rotate_left(1);
        let do_ = bci ^ bcu.rotate_left(1);
        let du = bco ^ bca.rotate_left(1);

        eba ^= da; let bca = eba;
        ege ^= de; let bce = ege.rotate_left(44);
        eki ^= di; let bci = eki.rotate_left(43);
        emo ^= do_; let bco = emo.rotate_left(21);
        esu ^= du; let bcu = esu.rotate_left(14);
        aba = bca ^ ((!bce) & bci);
        aba ^= KECCAK_RC[round + 1];
        abe = bce ^ ((!bci) & bco);
        abi = bci ^ ((!bco) & bcu);
        abo = bco ^ ((!bcu) & bca);
        abu = bcu ^ ((!bca) & bce);

        ebo ^= do_; let bca = ebo.rotate_left(28);
        egu ^= du; let bce = egu.rotate_left(20);
        eka ^= da; let bci = eka.rotate_left(3);
        eme ^= de; let bco = eme.rotate_left(45);
        esi ^= di; let bcu = esi.rotate_left(61);
        aga = bca ^ ((!bce) & bci);
        age = bce ^ ((!bci) & bco);
        agi = bci ^ ((!bco) & bcu);
        ago = bco ^ ((!bcu) & bca);
        agu = bcu ^ ((!bca) & bce);

        ebe ^= de; let bca = ebe.rotate_left(1);
        egi ^= di; let bce = egi.rotate_left(6);
        eko ^= do_; let bci = eko.rotate_left(25);
        emu ^= du; let bco = emu.rotate_left(8);
        esa ^= da; let bcu = esa.rotate_left(18);
        aka = bca ^ ((!bce) & bci);
        ake = bce ^ ((!bci) & bco);
        aki = bci ^ ((!bco) & bcu);
        ako = bco ^ ((!bcu) & bca);
        aku = bcu ^ ((!bca) & bce);

        ebu ^= du; let bca = ebu.rotate_left(27);
        ega ^= da; let bce = ega.rotate_left(36);
        eke ^= de; let bci = eke.rotate_left(10);
        emi ^= di; let bco = emi.rotate_left(15);
        eso ^= do_; let bcu = eso.rotate_left(56);
        ama = bca ^ ((!bce) & bci);
        ame = bce ^ ((!bci) & bco);
        ami = bci ^ ((!bco) & bcu);
        amo = bco ^ ((!bcu) & bca);
        amu = bcu ^ ((!bca) & bce);

        ebi ^= di; let bca = ebi.rotate_left(62);
        ego ^= do_; let bce = ego.rotate_left(55);
        eku ^= du; let bci = eku.rotate_left(39);
        ema ^= da; let bco = ema.rotate_left(41);
        ese ^= de; let bcu = ese.rotate_left(2);
        asa = bca ^ ((!bce) & bci);
        ase = bce ^ ((!bci) & bco);
        asi = bci ^ ((!bco) & bcu);
        aso = bco ^ ((!bcu) & bca);
        asu = bcu ^ ((!bca) & bce);
    }

    st[0] = aba;  st[1] = abe;  st[2] = abi;  st[3] = abo;  st[4] = abu;
    st[5] = aga;  st[6] = age;  st[7] = agi;  st[8] = ago;  st[9] = agu;
    st[10] = aka; st[11] = ake; st[12] = aki; st[13] = ako; st[14] = aku;
    st[15] = ama; st[16] = ame; st[17] = ami; st[18] = amo; st[19] = amu;
    st[20] = asa; st[21] = ase; st[22] = asi; st[23] = aso; st[24] = asu;
}

#[derive(Clone)]
pub struct ShakeScalar<const RATE: usize> {
    pub st: [u64; 25],
    pub pos: usize,
}

impl<const RATE: usize> ShakeScalar<RATE> {
    #[inline]
    pub fn new() -> Self {
        Self { st: [0u64; 25], pos: 0 }
    }

    #[inline]
    pub fn absorb(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.pos == 0 && input.len() >= RATE {
                for i in 0..(RATE / 8) {
                    let w = u64::from_le_bytes(input[i * 8..i * 8 + 8].try_into().unwrap());
                    self.st[i] ^= w;
                }
                keccak_f1600_scalar(&mut self.st);
                input = &input[RATE..];
            } else {
                let take = (RATE - self.pos).min(input.len());
                let state_bytes = unsafe {
                    core::slice::from_raw_parts_mut(self.st.as_mut_ptr() as *mut u8, 200)
                };
                for i in 0..take {
                    state_bytes[self.pos + i] ^= input[i];
                }
                self.pos += take;
                input = &input[take..];
                if self.pos == RATE {
                    keccak_f1600_scalar(&mut self.st);
                    self.pos = 0;
                }
            }
        }
    }

    #[inline]
    pub fn finalize(&mut self) {
        let state_bytes = unsafe {
            core::slice::from_raw_parts_mut(self.st.as_mut_ptr() as *mut u8, 200)
        };
        state_bytes[self.pos] ^= 0x1F;
        state_bytes[RATE - 1] ^= 0x80;
        keccak_f1600_scalar(&mut self.st);
        self.pos = 0;
    }

    #[inline]
    pub fn squeeze_block(&mut self, out: &mut [u8; RATE]) {
        for i in 0..(RATE / 8) {
            out[i * 8..i * 8 + 8].copy_from_slice(&self.st[i].to_le_bytes());
        }
        keccak_f1600_scalar(&mut self.st);
    }

    #[inline]
    pub fn squeeze(&mut self, mut out: &mut [u8]) {
        while !out.is_empty() {
            let take = (RATE - self.pos).min(out.len());
            let state_bytes = unsafe {
                core::slice::from_raw_parts(self.st.as_ptr() as *const u8, 200)
            };
            out[..take].copy_from_slice(&state_bytes[self.pos..self.pos + take]);
            self.pos += take;
            out = &mut out[take..];
            if self.pos == RATE && !out.is_empty() {
                keccak_f1600_scalar(&mut self.st);
                self.pos = 0;
            }
        }
    }
}

pub type Shake128Scalar = ShakeScalar<SHAKE128_RATE>;
pub type Shake256Scalar = ShakeScalar<SHAKE256_RATE>;

impl<const RATE: usize> Default for ShakeScalar<RATE> {
    fn default() -> Self {
        Self::new()
    }
}
