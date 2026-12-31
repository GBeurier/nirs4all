// Portable file bindings from the IO–DMD external-provider witness.
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

pub fn read_files(fixtures: &Path) -> BTreeMap<String, Vec<u8>> {
    [
        ("cohort/metadata.csv", "file-manifest-v2/metadata.csv"),
        ("measures/typed.csv", "file-manifest-v2/typed.csv"),
        ("measures/irregular.csv", "file-manifest-v2/irregular.csv"),
        ("measures/spectra.csv", "file-manifest-v2/spectra.csv"),
        ("lab/scene_a.hdr", "cube_region/scene_a.hdr"),
        ("lab/scene_a.dat", "cube_region/scene_a.dat"),
        ("lab/scene_b.hdr", "cube_region/scene_b.hdr"),
        ("lab/scene_b.dat", "cube_region/scene_b.dat"),
        ("a.png", "imported_source/a.png"),
        ("b.png", "imported_source/b.png"),
        ("c.png", "imported_source/c.png"),
        ("images.csv", "imported_source/images.csv"),
        ("markers.vcf", "imported_source/markers.vcf"),
        ("weather.csv", "imported_source/weather.csv"),
    ]
    .into_iter()
    .map(|(binding, path)| {
        let path = fixtures.join(path);
        let bytes = fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        (binding.to_owned(), bytes)
    })
    .collect()
}
