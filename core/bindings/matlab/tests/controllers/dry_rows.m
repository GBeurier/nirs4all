function made = dry_rows()
made = nirs4all.controller('keep', @(params, x, y, info) info.metadata.dry, 'metadata_only', true);
end
