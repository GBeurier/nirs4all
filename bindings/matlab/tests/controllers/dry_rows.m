function made = dry_rows()
made = nirs4all.controller('keep', @(params, x, y, info) info.metadata.dry, 'metadataOnly', true);
end
