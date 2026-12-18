// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "WingmanApp",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .executable(name: "WingmanApp", targets: ["WingmanApp"])
    ],
    targets: [
        .executableTarget(
            name: "WingmanApp",
            path: "Sources/WingmanApp",
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("Carbon")
            ]
        )
    ]
)
