use std::fs::File;
use std::io::{self, BufRead, Seek};
use std::path::Path;
use ndarray::{Array1, Array2, Zip};
use ndarray_linalg::{Eigh, UPLO};

mod settings;
mod data_structs;
use crate::data_structs::{Atom, Molecule};
use crate::settings::{NEWLINE_DELIMITER, FILEPATH};


#[derive(Debug)]
#[allow(dead_code)]
pub struct Header {
    timestep:   usize,
    n_atoms:    usize, 
    box_min:    Array1<f32>,
    box_max:    Array1<f32>,
    box_size:   Array1<f32>,
    column_layout: Vec<String>,
    field_assign_fns : Vec<fn(&mut Atom, &str)>,
}


struct Voxel {
    pos: [f32; 3],
    n: u32,
    q: Array2<f32>,
    local_polarization: Array1<f32>,
    molecule_indexes: Vec<usize>,
}

#[allow(dead_code)]
impl Voxel{
    fn new(pos: [f32; 3]) -> Voxel {
        Voxel {
            pos,
            n: 0,
            q: Array2::zeros((3, 3)),
            local_polarization: Array1::zeros(3),
            molecule_indexes: Vec::new(),
        }
    }

    fn add_molecule(&mut self, molecule: &Molecule) {
        self.molecule_indexes.push(molecule.id as usize);
    }

    fn merge_voxels(&mut self, other: &Voxel, molecules: &[Molecule]) {
        self.molecule_indexes.extend(&other.molecule_indexes);
        self.update(molecules);
    }

    fn update(&mut self, molecules: &[Molecule]) {
        self.n += self.molecule_indexes.len() as u32;
        // self.update_q(molecules);

        for mol_id in &self.molecule_indexes {
            Zip::from(&mut self.local_polarization)
                .and(&molecules[*mol_id].polarization)
                .for_each(|a, &b| *a += b);
        }
    }

    fn update_q(&mut self, molecules: &[Molecule]) {
        for &mol_id in &self.molecule_indexes {
            let director = &molecules[mol_id].director;
            Zip::indexed(&mut self.q).for_each(|(i, j), val| {
                *val += 1.5 * director[i] * director[j];
                if i == j {
                    *val -= 1.0 / 2.0;
                }
            });
        }

        self.q /= self.molecule_indexes.len() as f32;
    }

    fn local_director(&mut self, molecules: &[Molecule]) -> Array1<f32> {
        self.update_q(molecules);

        let (eigenvalues, eigenvectors) = self.q.eigh(UPLO::Upper).unwrap();

        let max_index = eigenvalues.len() - 1;        // Largest eigenvalue is the last
        let _max_lambda = eigenvalues[max_index];
        let max_eigenvector: Array1<f32> = eigenvectors.column(max_index).to_owned();

        max_eigenvector
    }

}

#[allow(dead_code)]
struct Grid {
    voxel_layout: [u32; 3],
    voxels: Vec<Voxel>,
}

#[allow(dead_code)]
impl Grid {
    fn new(voxel_layout: [u32; 3]) -> Grid {
        let mut voxels = Vec::with_capacity((voxel_layout[0] * voxel_layout[1] * voxel_layout[2]) as usize);
        for x in 0..voxel_layout[0] {
            for y in 0..voxel_layout[1] {
                for z in 0..voxel_layout[2] {
                    let pos = [
                        (x as f32 + 0.5)  / voxel_layout[0] as f32,
                        (y as f32 + 0.5)  / voxel_layout[1] as f32,
                        (z as f32 + 0.5)  / voxel_layout[2] as f32,
                    ];
                    voxels.push(Voxel::new(pos));
                }
            }
        }
        Grid { voxel_layout, voxels }
    }

    fn get(&mut self, indices: [u32; 3]) -> &mut Voxel {
        if indices[0] > self.voxel_layout[0] || indices[1] > self.voxel_layout[1] || indices[2] > self.voxel_layout[2] {
            panic!("Index out of bounds in Grid::get. Indices: {:?}", indices);
        }

        let index = (indices[2] + indices[1] * self.voxel_layout[2] + indices[0] * self.voxel_layout[1] * self.voxel_layout[2]) as usize;
        &mut self.voxels[index]
    }

    fn assign_molecule(&mut self, molecule: &Molecule, box_size: &Array1<f32>) {
        let com = &molecule.com;
        let indices: [u32; 3] = std::array::from_fn(|i| {
            (com[i] * self.voxel_layout[i] as f32 / box_size[i]) as u32
        });

        let voxel = self.get(indices);
        voxel.add_molecule(molecule);
    }

    fn update_voxels(&mut self, molecules: &[Molecule]) {
        for voxel in self.voxels.iter_mut() {
            voxel.update(molecules);
        }
    }
}


fn main() {
    let path = Path::new(FILEPATH);
    let offsets = get_snapshot_offsets(path);
    let file = File::open(path).unwrap(); 
    let mut buf_reader = io::BufReader::new(file);


    let mut grid = Grid::new(settings::VOXEL_LAYOUT);
    for snapshot_offset in &offsets[0..10] {
        // parse snapshot
        let header = read_snapshot_header(&mut buf_reader, *snapshot_offset as u64);

        let mut atoms: Vec<Atom> = vec![Atom::new(); header.n_atoms];
        for atom in atoms.iter_mut() {
            let mut atom_line = String::new();
            buf_reader.read_line(&mut atom_line).unwrap();
            
            // TODO: pass ref to Vec<Atom> instead of atom -> allow for clearning vector between snapshots
            parse_line_to_atom(&atom_line, atom, &header);
        }

        let mut molecules = create_molecules(&atoms);
        for molecule in molecules.iter_mut() {
            molecule.update(&header.box_size, &atoms);
        }   

        for molecule in &molecules {
            grid.assign_molecule(molecule, &header.box_size);
        }

        grid.update_voxels(&molecules);


        println!("Parsed snapshot with timestep: {}", header.timestep);
    }
}
// TODO:
// add printing results in the legacy format
// compare the results in the legacy format with peter-case's density heatmap
// add printing results in the .json format
// add multithreading
// optimize performance with flamegraph

// ------------------------------------------------------------------------------------------------------

fn parse_line_to_atom(atom_line: &str, atom: &mut Atom, header: &Header) {
    for (value, assign_fn) in atom_line.split_whitespace().zip(header.field_assign_fns.iter()) {
        assign_fn(atom, value);
    }
}

// ------------------------------------------------------------------------------------------------------

fn create_molecules(atoms: &[Atom]) -> Vec<Molecule> {
    let max_mol_id = atoms.iter().map(|atom| atom.mol).max().unwrap();

    let mut molecules: Vec<Molecule> = vec![Molecule::new(); (max_mol_id + 1) as usize];

    for atom in atoms {
        molecules[atom.mol as usize].atom_indexes.push(atom.mol as usize);
    }

    molecules
}

// ------------------------------------------------------------------------------------------------------

fn get_snapshot_offsets(path: &Path) -> Vec<usize> {
    let mut current_offset: usize = 0;
    let mut offsets = Vec::new();

    let file = match File::open(path) {
        Ok(f) => f,
        Err(_e) => return offsets,
    };

    let buf_reader = io::BufReader::new(file);
    for line in buf_reader.lines().map_while(Result::ok) {
        if line.starts_with("ITEM") && line.ends_with("TIMESTEP") {
            offsets.push(current_offset);
        }

        current_offset += line.len() + NEWLINE_DELIMITER.len();
    }

    offsets
}

// ------------------------------------------------------------------------------------------------------

fn read_snapshot_header<R: BufRead + Seek>(buf_reader: &mut R, snapshot_offset: u64) -> Header{
    buf_reader.seek(io::SeekFrom::Start(snapshot_offset)).unwrap();
    let mut header_lines = String::with_capacity(1024);
    for _ in 0..9 {
        buf_reader.read_line(&mut header_lines).unwrap();
    }

    let header_vec = header_lines.split(NEWLINE_DELIMITER).collect::<Vec<&str>>();
    let x_range: [f32; 2] = header_vec[5].split_whitespace().map(|s| s.parse::<f32>().unwrap()).collect::<Vec<f32>>().try_into().unwrap();
    let y_range: [f32; 2] = header_vec[6].split_whitespace().map(|s| s.parse::<f32>().unwrap()).collect::<Vec<f32>>().try_into().unwrap();
    let z_range: [f32; 2] = header_vec[7].split_whitespace().map(|s| s.parse::<f32>().unwrap()).collect::<Vec<f32>>().try_into().unwrap();
    let column_layout: Vec<String> = header_vec[8].split_whitespace()
                    .filter(|&s| s != "ITEM:" && s != "ATOMS")
                    .map(|s| s.to_string())
                    .collect();      
    let field_assign_fns : Vec<fn(&mut Atom, &str)> = column_layout.clone().into_iter()
                    .map(|column| match column.as_str() {
                        "id"      => Atom::assign_id,
                        "mol"     => Atom::assign_mol,
                        "element" => Atom::assign_elem,
                        "xu"      => Atom::assign_xu,
                        "yu"      => Atom::assign_yu,
                        "zu"      => Atom::assign_zu,
                        "R"       => Atom::assign_r,
                        "G"       => Atom::assign_g,
                        "B"       => Atom::assign_b,
                        _ => panic!("Unknown field: {}", column),
                    })
                    .collect();


    Header {
        timestep: header_vec[1].parse::<usize>().unwrap(),
        n_atoms:  header_vec[3].parse::<usize>().unwrap(),
        box_min:  Array1::from(vec![x_range[0], y_range[0], z_range[0]]),
        box_max:  Array1::from(vec![x_range[1], y_range[1], z_range[1]]),
        box_size: Array1::from(vec![x_range[1] - x_range[0], y_range[1] - y_range[0], z_range[1] - z_range[0]]),
        column_layout,
        field_assign_fns,
    }
}
