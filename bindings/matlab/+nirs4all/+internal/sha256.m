function text = sha256(value)
%SHA256 Digest of the UTF-8 bytes of a text.
if exist('OCTAVE_VERSION', 'builtin') == 5, text = hash('sha256', value); return; end
digest = java.security.MessageDigest.getInstance('SHA-256');
text = sprintf('%02x', typecast(digest.digest(unicode2native(value, 'UTF-8')), 'uint8'));
end
