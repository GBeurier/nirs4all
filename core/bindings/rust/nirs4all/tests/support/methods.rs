//! Local owner tests are optional outside a qualified Methods environment.
pub fn available() -> bool {
    let Some(path) = std::env::var_os("NIRS4ALL_METHODS_LIB") else {
        assert_ne!(
            std::env::var("NIRS4ALL_CORE_REQUIRE_METHODS_PARITY").as_deref(),
            Ok("1"),
            "strict Methods parity requires NIRS4ALL_METHODS_LIB"
        );
        eprintln!("skipping native Methods test: NIRS4ALL_METHODS_LIB is not set");
        return false;
    };
    let expected = std::env::var("N4M_EXPECTED_LIBRARY_SHA256");
    if std::env::var("NIRS4ALL_CORE_REQUIRE_METHODS_PARITY").as_deref() == Ok("1") {
        assert!(
            expected.is_ok(),
            "strict Methods parity requires N4M_EXPECTED_LIBRARY_SHA256"
        );
    }
    if let Ok(expected) = expected {
        use sha2::Digest;
        assert_eq!(
            format!("{:x}", sha2::Sha256::digest(std::fs::read(path).unwrap())),
            expected
        );
    }
    true
}
