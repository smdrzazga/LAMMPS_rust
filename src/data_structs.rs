use ndarray::Array1;
use ndarray::Zip;

use crate::settings::{ATOMS_PER_MOLECULE, WRAP_PERIODIC_BOUNDARY, EPSILON};


#[derive(Debug, Clone)]
pub struct Atom {
    pub id: i32,
    pub mol: i32,
    pub elem: char,
    pub pos: Array1<f32>,
    pub col: Array1<f32>,
}

impl Atom {
    pub fn new() -> Atom {
        Atom {
            id: 0,
            mol: 0,
            elem: ' ',
            pos: Array1::zeros(3),
            col: Array1::zeros(3),
        }
    }

    pub fn assign_id(&mut self, v: &str)    { self.id = v.parse().unwrap()}

    pub fn assign_mol(&mut self, v: &str)   { self.mol = v.parse().unwrap(); }

    pub fn assign_elem(&mut self, v: &str)  { self.elem = v.chars().next().unwrap(); }

    pub fn assign_xu(&mut self, v: &str)    { self.pos[0] = v.parse().unwrap(); }

    pub fn assign_yu(&mut self, v: &str)    { self.pos[1] = v.parse().unwrap(); }

    pub fn assign_zu(&mut self, v: &str)    { self.pos[2] = v.parse().unwrap(); }

    pub fn assign_r(&mut self, v: &str)     { self.col[0] = v.parse().unwrap(); }

    pub fn assign_g(&mut self, v: &str)     { self.col[1] = v.parse().unwrap(); }

    pub fn assign_b(&mut self, v: &str)     { self.col[2] = v.parse().unwrap(); }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct Molecule {
    pub id: i32,
    pub atom_indexes: Vec<usize>,
    pub com: Array1<f32>,
    pub director: Array1<f32>,
    pub polarization: Array1<f32>,
}

impl Molecule {
    pub fn new() -> Molecule {
        Molecule { 
            id: 0, 
            atom_indexes: Vec::with_capacity(ATOMS_PER_MOLECULE), 
            com: Array1::zeros(3), 
            director: Array1::zeros(3),
            polarization: Array1::zeros(3),
        }
    }

    pub fn update(&mut self, box_size: &Array1<f32>, atoms: &[Atom]) {
        self.compute_director(atoms);
        self.compute_polarization(atoms);
        self.compute_com(atoms);

        if WRAP_PERIODIC_BOUNDARY {
            self.wrap_com(box_size);
        } 
    }

    fn compute_director(&mut self, atoms: &[Atom]) {
        self.director.fill(0.0);
        if self.atom_indexes.is_empty() {
            return;
        }

        let last_atom_index = *self.atom_indexes.last().unwrap();
        let first_atom_index = *self.atom_indexes.first().unwrap();
        self.director = &atoms[last_atom_index].pos - &atoms[first_atom_index].pos;

        if self.director[2] < 0.0 {                 // directors are unoriented - always keep them upwards
            self.director *= -1.0; 
        }

        let norm = self.director.mapv(|x| x * x).sum().sqrt();
        if norm < EPSILON {
            return;
        }

        self.director /= norm;
    }

    fn compute_polarization(&mut self, atoms: &[Atom]) {
        if self.atom_indexes.is_empty() {
            self.polarization.fill(0.0);
            return;
        }

        let first_atom_index = *self.atom_indexes.first().unwrap();
        let last_atom_index  = *self.atom_indexes.last().unwrap();
        let mid_atom_index   =  self.atom_indexes.len() / 2;

        let mut polarization = Array1::zeros(3);
        Zip::from(&mut polarization)
            .and(&atoms[first_atom_index].pos)
            .and(&atoms[mid_atom_index].pos)
            .and(&atoms[last_atom_index].pos)
            .for_each(|p, &f, &m, &l| {
                *p = m - (f + l) / 2.0;
        });

        polarization /= polarization.mapv(|x| x * x).sum().sqrt();

        self.polarization.assign(&polarization);
    }
    
    fn compute_com(&mut self, atoms: &[Atom]) {
        self.com.fill(0.0);
        for &i in &self.atom_indexes {
            self.com += &atoms[i].pos;
        }

        self.com /= self.atom_indexes.len() as f32;
    }

    fn wrap_com(&mut self, box_size: &Array1<f32>) {
        self.com -= box_size;
        for i in 0..3 {
            self.com[i] = self.com[i].rem_euclid(box_size[i]);
        }
    }
}
