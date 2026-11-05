package org.photoranker.app.data

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import org.photoranker.core.upload.HashCache

/**
 * Кэш хэшей по `(адрес, размер, mtime)`: повторная отправка той же галереи не читает
 * файлы заново — сервер по хэшам сразу ответит, что у него уже есть.
 */
class HashCacheDb(context: Context) : SQLiteOpenHelper(context.applicationContext, "hashes.db", null, 1), HashCache {
    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL("CREATE TABLE hashes (key TEXT PRIMARY KEY, hash TEXT NOT NULL, at INTEGER NOT NULL)")
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {}

    override fun get(key: String): String? =
        readableDatabase.rawQuery("SELECT hash FROM hashes WHERE key = ?", arrayOf(key)).use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }

    override fun put(key: String, hash: String) {
        val values = ContentValues().apply {
            put("key", key)
            put("hash", hash)
            put("at", System.currentTimeMillis())
        }
        writableDatabase.insertWithOnConflict("hashes", null, values, SQLiteDatabase.CONFLICT_REPLACE)
    }

    /** Старше года — долой: ключи с mtime всё равно устарели. */
    fun prune(olderThanMs: Long = 365L * 24 * 3600 * 1000) {
        writableDatabase.delete("hashes", "at < ?", arrayOf((System.currentTimeMillis() - olderThanMs).toString()))
    }
}
