import { DetectedBoxObject } from './localClassifier';

export interface SavedAnalyzedSnapshot {
  id: string;
  createdAt: string;
  timestampLabel: string;
  source: 'simulator' | 'webcam' | 'image';
  scanMode: string;
  imageDataUrl: string;
  width: number;
  height: number;
  hasDanger: boolean;
  objects: DetectedBoxObject[];
}

const SNAPSHOT_DB_NAME = 'ecobot_analyzed_snapshots_v1';
const SNAPSHOT_STORE = 'snapshots';
const MAX_SAVED_SNAPSHOTS = 100;

function openSnapshotDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB is not available'));
      return;
    }
    const req = indexedDB.open(SNAPSHOT_DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(SNAPSHOT_STORE)) {
        db.createObjectStore(SNAPSHOT_STORE, { keyPath: 'id' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Failed to open snapshots DB'));
  });
}

export async function getAllSavedSnapshots(): Promise<SavedAnalyzedSnapshot[]> {
  try {
    const db = await openSnapshotDb();
    const rows = await new Promise<SavedAnalyzedSnapshot[]>((resolve, reject) => {
      const tx = db.transaction(SNAPSHOT_STORE, 'readonly');
      const req = tx.objectStore(SNAPSHOT_STORE).getAll();
      req.onsuccess = () => resolve((req.result as SavedAnalyzedSnapshot[]) || []);
      req.onerror = () => reject(req.error);
    });
    return rows.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
  } catch {
    return [];
  }
}

export async function saveAnalyzedSnapshot(
  entry: SavedAnalyzedSnapshot
): Promise<SavedAnalyzedSnapshot[]> {
  try {
    const db = await openSnapshotDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(SNAPSHOT_STORE, 'readwrite');
      tx.objectStore(SNAPSHOT_STORE).put(entry);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });

    const all = await getAllSavedSnapshots();
    if (all.length > MAX_SAVED_SNAPSHOTS) {
      const stale = all.slice(MAX_SAVED_SNAPSHOTS);
      const tx = db.transaction(SNAPSHOT_STORE, 'readwrite');
      const store = tx.objectStore(SNAPSHOT_STORE);
      for (const s of stale) {
        store.delete(s.id);
      }
      return all.slice(0, MAX_SAVED_SNAPSHOTS);
    }
    return all;
  } catch {
    return [];
  }
}

export async function deleteSavedSnapshot(id: string): Promise<void> {
  try {
    const db = await openSnapshotDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(SNAPSHOT_STORE, 'readwrite');
      tx.objectStore(SNAPSHOT_STORE).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    // ignore
  }
}

export async function clearSavedSnapshots(): Promise<void> {
  try {
    const db = await openSnapshotDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(SNAPSHOT_STORE, 'readwrite');
      tx.objectStore(SNAPSHOT_STORE).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    // ignore
  }
}
