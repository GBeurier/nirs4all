import { inspect_n4a_container, type N4aInspectionPort, type N4aInspectionDocument } from '../../src/index.js';

const port: N4aInspectionPort = {
  owner: 'example', content_type: 'example.document', version: 1,
  inspect: (_bytes, artifact) => ({ artifact_id: artifact.id, kind: 'document', title: artifact.id,
    status: 'not_evaluated', detail: 'Report only', fields: [], tables: [] }),
};
async function inspectionConsumer(file: Blob): Promise<N4aInspectionDocument> {
  const session = await inspect_n4a_container(file, { previewers: [port] });
  try { const report = session.report(); await session.preview('example', { max_rows: 32 }); return report; }
  finally { session.close(); }
}
void inspectionConsumer;
