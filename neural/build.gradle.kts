// Optional module: adds a local sentence-embedding model. The core project stays dependency-free.
plugins { kotlin("jvm") }

repositories { mavenCentral() }

java { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
kotlin { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) } }

dependencies {
    implementation(project(":"))
    implementation("dev.langchain4j:langchain4j-embeddings-all-minilm-l6-v2:1.25.0-beta35")
    // Newer ONNX Runtime builds need a newer msvcp140.dll than some Windows JDKs bundle, and then fail with
    // "DLL initialization routine failed". 1.17.3 predates that and has every API LangChain4j uses here.
    implementation("com.microsoft.onnxruntime:onnxruntime") { version { strictly("1.17.3") } }
    testImplementation(kotlin("test"))
}

tasks.test { useJUnitPlatform(); testLogging { events("passed", "failed"); showStandardStreams = true } }

// Named "neural", not "run", so the root project's `run` task keeps working on its own.
tasks.register<JavaExec>("neural") {
    group = "application"
    description = "ask <question> | tune | dev | heldout | rerank, using the MiniLM models"
    mainClass.set("neural.MainKt")
    classpath = sourceSets["main"].runtimeClasspath
}
