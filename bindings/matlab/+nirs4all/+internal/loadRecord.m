function result = loadRecord(path, profile, id)
%LOADRECORD Read a result of saveRecord, of any language.
record = nirs4all.workspace(path, 'read_record', 'profile', profile, 'recordId', id, 'readOnly', true);
if isempty(record), error('nirs4all:Argument', 'The workspace has no record %s of %s', id, profile); end
text = nirs4all.internal.member(record.payload_json, 'result'); result = nirs4all.internal.fromJSON(text); result.native_json = text;
end
