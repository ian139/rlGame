package com.rlgame.engine

import java.io.File
import kotlin.system.exitProcess

/**
 * Does a saved game plus a gameId replay identically?
 *
 * Plays two copies of the same save, with the same gameId, in lockstep and compares the full
 * serialized state (minus wall-clock fields) after every turn, two ways:
 *   exact   - byte-identical serialization, including collection iteration order
 *   content - same game content, ignoring collection order (see Headless.canonical)
 * Play continues past an exact divergence and stops at the first content divergence.
 * Then repeats with a different gameId to confirm the key changes the game.
 *
 * Output (stdout, one fact per line):
 *   RLG save <path> <created|loaded>
 *   RLG digest <turn> <exact> <content>         every turn, for cross-process comparison
 *   RLG exact identical-through <n> | RLG exact diverged-at <turn>
 *   RLG content identical-through <n> | RLG content diverged-at <turn>, then RLG diff lines
 *   RLG other-key content diverged-at <turn> | RLG other-key content identical-through <n>
 *
 * Args: --turns 150 --players 2 --size small --map-seed 42 --save /tmp/rlgame-base.json --key seed-1
 */
fun main(args: Array<String>) {
    val turns = Headless.arg(args, "turns", "150").toInt()
    val players = Headless.arg(args, "players", "2").toInt()
    val size = Headless.arg(args, "size", "small")
    val mapSeed = Headless.arg(args, "map-seed", "42").toLong()
    val savePath = File(Headless.arg(args, "save", "/tmp/rlgame-base.json"))
    val key = Headless.arg(args, "key", "seed-1")

    Headless.boot()

    val save = if (savePath.isFile) {
        println("RLG save ${savePath.path} loaded"); savePath.readText()
    } else {
        val text = Headless.save(Headless.newGame(players, size, mapSeed))
        savePath.writeText(text)
        println("RLG save ${savePath.path} created"); text
    }

    val a = Headless.fromSave(save, key)
    val b = Headless.fromSave(save, key)
    var exactDiverged: Int? = null
    var contentDiverged: Int? = null
    for (t in 1..turns) {
        a.nextTurn(); b.nextTurn()
        val sa = Headless.stateJson(a)
        val sb = Headless.stateJson(b)
        val ea = Headless.exactDigest(sa)
        val ca = Headless.canonical(sa)
        val cb = Headless.canonical(sb)
        val contentA = Headless.contentDigest(ca)
        println("RLG digest ${a.turns} $ea $contentA")
        if (exactDiverged == null && ea != Headless.exactDigest(sb)) exactDiverged = a.turns
        if (contentA != Headless.contentDigest(cb)) {
            contentDiverged = a.turns
            Headless.diff(ca, cb).forEach { println("RLG diff $it") }
            break
        }
    }
    println(exactDiverged?.let { "RLG exact diverged-at $it" } ?: "RLG exact identical-through ${a.turns}")
    println(contentDiverged?.let { "RLG content diverged-at $it" } ?: "RLG content identical-through ${a.turns}")

    val c = Headless.fromSave(save, key)
    val d = Headless.fromSave(save, "$key-other")
    var otherKeyResult = "identical-through $turns"
    for (t in 1..turns) {
        c.nextTurn(); d.nextTurn()
        val cc = Headless.contentDigest(Headless.canonical(Headless.stateJson(c)))
        if (cc != Headless.contentDigest(Headless.canonical(Headless.stateJson(d)))) {
            otherKeyResult = "diverged-at ${c.turns}"; break
        }
    }
    println("RLG other-key content $otherKeyResult")

    System.out.flush()
    exitProcess(0) // Unciv's Concurrency pool is non-daemon
}
