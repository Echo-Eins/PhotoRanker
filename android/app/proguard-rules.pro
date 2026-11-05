# kotlinx.serialization: сериализаторы ищутся отражением по имени класса
-keepattributes *Annotation*, InnerClasses
-dontnote kotlinx.serialization.AnnotationsKt
-keepclassmembers @kotlinx.serialization.Serializable class ** {
    *** Companion;
    *** INSTANCE;
    kotlinx.serialization.KSerializer serializer(...);
}
-keep,includedescriptorclasses class org.photoranker.**$$serializer { *; }
-keepclasseswithmembers class org.photoranker.** {
    kotlinx.serialization.KSerializer serializer(...);
}
# OkHttp: платформенные классы ищутся отражением
-dontwarn org.bouncycastle.**
-dontwarn org.conscrypt.**
-dontwarn org.openjsse.**
