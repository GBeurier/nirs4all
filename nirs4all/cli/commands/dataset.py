"""Dataset CLI commands: validate, inspect, export and compare dataset configurations.

nirs4all-io reads the configurations.
"""

import json
import sys
from pathlib import Path
from typing import Any

import yaml


def _describe(config_path: str) -> Any:
    """Return the description of a configuration, or end the command with a message."""
    from nirs4all.data.reading import describe

    try:
        return describe(config_path)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        print(f"Error: Could not load configuration from {config_path}: {exc}")
        sys.exit(1)

def _declared(config_path: str) -> dict[str, Any]:
    """Return a configuration as one mapping: its name, its settings and what IO loads."""
    description = _describe(config_path)
    settings = {key: value for key, value in description.settings.items() if value is not None}
    return {**description.spec, **settings, "name": description.name}

def dataset_validate(args):
    """Validate a dataset configuration file."""
    from nirs4all.config.validator import get_validation_summary, validate_dataset_config

    is_valid, errors, warnings = validate_dataset_config(args.config_file, check_files=args.check_files)
    if args.format == "json":
        print(json.dumps({"config_path": args.config_file, "is_valid": is_valid, "errors": errors, "warnings": warnings}, indent=2))
    else:
        print(get_validation_summary(is_valid, errors, warnings, args.config_file))
        if args.verbose and is_valid:
            print(yaml.safe_dump(_declared(args.config_file), sort_keys=False))
    sys.exit(0 if is_valid else 1)

def dataset_inspect(args):
    """Show what a dataset configuration declares."""
    import nirs4all_io as nio

    from nirs4all.data.reading import referenced_files

    declared = _declared(args.config_file)
    print(f"Dataset Configuration: {args.config_file}")
    print("=" * 60)
    print(yaml.safe_dump(declared, sort_keys=False))
    if args.detect:
        print("Auto-detected Parameters:")
        for path in referenced_files(declared):
            if path.exists():
                print(yaml.safe_dump(json.loads(json.dumps(nio.infer(str(path))["params"])), sort_keys=False))

def dataset_export(args):
    """Export a dataset configuration to the normalized format."""
    declared = _declared(args.config_file)
    text = yaml.safe_dump(declared, sort_keys=True, allow_unicode=True) if args.format == "yaml" else json.dumps(declared, indent=2, sort_keys=True, ensure_ascii=False)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"Exported to: {args.output}")
    else:
        print(text)

def dataset_diff(args):
    """Compare two dataset configurations."""
    old, new = _declared(args.config1), _declared(args.config2)
    keys = {
        "added": sorted(new.keys() - old.keys()),
        "removed": sorted(old.keys() - new.keys()),
        "changed": sorted(key for key in old.keys() & new.keys() if old[key] != new[key]),
    }
    if args.format == "json":
        print(json.dumps({"config1": args.config1, "config2": args.config2, "is_identical": not any(keys.values()), **keys}, indent=2))
        return
    print(f"Comparing: {args.config1} vs {args.config2}")
    print("=" * 60)
    for change, names in keys.items():
        for key in names:
            print(f"{change} {key}: {old.get(key)!r} -> {new.get(key)!r}")
    if not any(keys.values()):
        print("(no differences)")

def add_dataset_commands(subparsers):
    """Add dataset commands to CLI."""

    # Dataset command group
    dataset_parser = subparsers.add_parser(
        'dataset',
        help='Dataset configuration commands'
    )
    dataset_subparsers = dataset_parser.add_subparsers(dest='dataset_command')

    # dataset validate
    validate_parser = dataset_subparsers.add_parser(
        'validate',
        help='Validate a dataset configuration file'
    )
    validate_parser.add_argument(
        'config_file',
        type=str,
        help='Path to the dataset configuration file (JSON, YAML, or folder path)'
    )
    validate_parser.add_argument(
        '--check-files',
        action='store_true',
        default=True,
        help='Check that referenced data files exist (default: true)'
    )
    validate_parser.add_argument(
        '--no-check-files',
        action='store_false',
        dest='check_files',
        help='Do not check if referenced data files exist'
    )
    validate_parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Show detailed validation information'
    )
    validate_parser.add_argument(
        '-f', '--format',
        type=str,
        choices=['text', 'json'],
        default='text',
        help='Output format (default: text)'
    )
    validate_parser.set_defaults(func=dataset_validate)

    # dataset inspect
    inspect_parser = dataset_subparsers.add_parser(
        'inspect',
        help='Inspect a dataset configuration'
    )
    inspect_parser.add_argument(
        'config_file',
        type=str,
        help='Path to the dataset configuration file'
    )
    inspect_parser.add_argument(
        '--detect',
        action='store_true',
        help='Auto-detect file parameters (delimiter, encoding, etc.)'
    )
    inspect_parser.set_defaults(func=dataset_inspect)

    # dataset export
    export_parser = dataset_subparsers.add_parser(
        'export',
        help='Export dataset configuration to normalized format'
    )
    export_parser.add_argument(
        'config_file',
        type=str,
        help='Path to the dataset configuration file'
    )
    export_parser.add_argument(
        '-o', '--output',
        type=str,
        help='Output file path (prints to stdout if not specified)'
    )
    export_parser.add_argument(
        '-f', '--format',
        type=str,
        choices=['yaml', 'json'],
        default='yaml',
        help='Output format (default: yaml)'
    )
    export_parser.set_defaults(func=dataset_export)

    # dataset diff
    diff_parser = dataset_subparsers.add_parser(
        'diff',
        help='Compare two dataset configurations'
    )
    diff_parser.add_argument(
        'config1',
        type=str,
        help='Path to first configuration file'
    )
    diff_parser.add_argument(
        'config2',
        type=str,
        help='Path to second configuration file'
    )
    diff_parser.add_argument(
        '-f', '--format',
        type=str,
        choices=['text', 'json'],
        default='text',
        help='Output format (default: text)'
    )
    diff_parser.set_defaults(func=dataset_diff)
